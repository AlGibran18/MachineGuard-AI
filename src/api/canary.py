"""Route a controlled share of prediction traffic to a pinned, approved staging model."""

import hashlib
import json
import logging
import os
import re
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

import httpx
from fastapi import FastAPI, Header, HTTPException, Path as ApiPath, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from src import __version__
from src.access_keys import client_headers
from src.api.metrics import rejection_counter
from src.api.schemas import (
    DETECTOR_UNAVAILABLE, EXPLANATION_UNAVAILABLE, AnalysisResponse, AnomalyResponse, Explanation, FeedbackRequest,
    HealthResponse, PredictionRequest, PredictionResponse,
)
from src.api.security import AccessPolicy, SecurityMiddleware
from src.models.margins import matches_score, reconstructs_margin
from src.monitoring.canary_feedback import CanaryFeedbackStore
from src.monitoring.feedback import FeedbackConflict, PredictionNotFound


BACKENDS = ("champion", "challenger")
FALLBACK_REASONS = ("champion_unverified", "challenger_unavailable", "challenger_identity_mismatch")
REQUEST_ID = r"[A-Za-z0-9._:-]{1,128}"
RUN_ID = r"^[a-f0-9]{32}$"
NO_BACKEND_ACCESS = "The canary gateway has no valid access to the prediction service."
VERSION = r"^[1-9][0-9]*$"
RequestIdHeader = Annotated[str | None, Header(alias="X-Request-ID", pattern=REQUEST_ID)]

logger = logging.getLogger("uvicorn.error")


class ChampionIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model_run_id: str = Field(pattern=RUN_ID)
    model_version: str = Field(pattern=VERSION)
    decision_threshold: float = Field(ge=0, le=1, allow_inf_nan=False)


class ChallengerIdentity(ChampionIdentity):
    registry_model: str
    model_source: Literal["demo", "observed"]
    approval_run_id: str = Field(pattern=RUN_ID)
    deployment_id: str = Field(pattern=r"^[a-f0-9]{64}$")


class CanaryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    percentage: int = Field(ge=0, le=100)
    allow_demo: bool = False
    champion: ChampionIdentity
    challenger: ChallengerIdentity

    def check_source(self) -> None:
        source = self.challenger.model_source
        if ((source == "demo") != self.allow_demo
                or self.challenger.registry_model != f"machineguard-feedback-{source}-candidate"):
            raise ValueError("The canary source must match its approved registry and explicit demo setting.")


class FinalCanaryConfig(CanaryConfig):
    percentage: Literal[100]
    promotion_id: str = Field(pattern=RUN_ID)


class CanaryPrediction(PredictionResponse):
    request_id: str
    assigned_route: Literal["champion", "challenger"]
    served_route: Literal["champion", "challenger"]
    model_source: Literal["benchmark", "demo", "observed"]
    fallback_reason: str | None = None
    registry_model: str | None = None
    approval_run_id: str | None = None
    deployment_id: str | None = None
    promotion_id: str | None = None
    rollout_id: str | None = None
    canary_event_id: str | None = None


class CanaryAnalysis(AnalysisResponse):
    prediction: CanaryPrediction


def assigned_route(request_id: str, percentage: int) -> str:
    bucket = int.from_bytes(hashlib.sha256(request_id.encode()).digest()[:8], "big") % 100
    return "challenger" if bucket < percentage else "champion"


class CanaryMetrics:
    def __init__(self, percentage: int):
        self.registry = CollectorRegistry()
        self.assignments = Counter("machineguard_canary_assignments_total", "Original routing assignments.",
                                   ("route",), registry=self.registry)
        self.predictions = Counter("machineguard_canary_predictions_total", "Successful predictions by serving route.",
                                   ("route",), registry=self.registry)
        self.alerts = Counter("machineguard_canary_alerts_total", "Successful failure alerts by serving route.",
                              ("route",), registry=self.registry)
        self.calls = Counter("machineguard_canary_backend_calls_total", "Backend requests and errors.",
                             ("backend", "operation", "outcome"), registry=self.registry)
        self.latency = Histogram("machineguard_canary_backend_duration_seconds", "Backend request and validation latency.",
                                 ("backend", "operation", "outcome"), registry=self.registry)
        self.fallbacks = Counter("machineguard_canary_fallbacks_total", "Challenger assignments redirected to Champion.",
                                 ("reason",), registry=self.registry)
        self.errors = Counter("machineguard_canary_prediction_errors_total", "Predictions that could not be served.", registry=self.registry)
        self.weight = Gauge("machineguard_canary_challenger_weight_percent", "Configured Challenger routing percentage.", registry=self.registry)
        self.enabled = Gauge("machineguard_canary_challenger_enabled", "Whether Challenger routing is enabled.", registry=self.registry)
        self.rejections = rejection_counter(self.registry)
        self.weight.set(percentage)
        self.enabled.set(int(percentage > 0))
        for route in BACKENDS:
            self.assignments.labels(route)
            self.predictions.labels(route)
            self.alerts.labels(route)
            for operation in ("health", "predict", "analyze", "detect-anomaly"):
                for outcome in ("success", "error"):
                    self.calls.labels(route, operation, outcome)
                    self.latency.labels(route, operation, outcome)
        for reason in FALLBACK_REASONS:
            self.fallbacks.labels(reason)


class BackendUnavailable(ValueError):
    pass


class IdentityMismatch(BackendUnavailable):
    pass


class CanaryRouter:
    def __init__(self, config: CanaryConfig, client: httpx.Client, metrics: CanaryMetrics):
        config.check_source()
        self.config, self.client, self.metrics = config, client, metrics
        self.urls = {"champion": "http://api:8000", "challenger": "http://staging-api:8001"}
        if isinstance(config, FinalCanaryConfig):
            self.urls["challenger"] = "http://production-api:8003"
        self.disabled_reason = None
        self.lock = Lock()

    def post(self, backend: str, operation: str, payload: PredictionRequest) -> httpx.Response:
        """Send readings with the current gateway key. The key file is read again after a rotation."""
        try:
            headers = client_headers()
        except (OSError, ValueError) as error:
            logger.error("The gateway key could not be read (%s).", type(error).__name__)
            raise HTTPException(status_code=503, detail=NO_BACKEND_ACCESS) from error
        response = self.client.post(f"{self.urls[backend]}/{operation}", json=payload.model_dump(), headers=headers)
        # A busy backend or a wrong key says nothing about the model, so neither may end the rollout.
        if response.status_code == 429:
            wait = response.headers.get("Retry-After", "1")
            raise HTTPException(status_code=429, detail="The prediction service is busy. Try again later.",
                                headers={"Retry-After": wait})
        if response.status_code in (401, 403):
            logger.error("The %s backend rejected the gateway key with HTTP %s.", backend, response.status_code)
            raise HTTPException(status_code=503, detail=NO_BACKEND_ACCESS)
        return response

    def call(self, backend: str, operation: str, payload: PredictionRequest | None = None, *, pinned: bool = False) -> dict:
        return self.exchange(backend, operation, payload, pinned=pinned)[0]

    def exchange(self, backend: str, operation: str, payload: PredictionRequest | None = None,
                 *, pinned: bool = False) -> tuple[dict, dict]:
        """Return the verified health or prediction result with the full backend response."""
        start, outcome = perf_counter(), "error"
        try:
            response = (self.client.get(f"{self.urls[backend]}/{operation}") if payload is None
                        else self.post(backend, operation, payload))
            response.raise_for_status()
            document = response.json()
            body = document.get("prediction") if operation == "analyze" and isinstance(document, dict) else document
            if not isinstance(body, dict):
                raise BackendUnavailable("Backend response is not an object.")
            schema = HealthResponse if operation == "health" else PredictionResponse
            parsed = schema.model_validate(body, strict=True)
            if not re.fullmatch(RUN_ID, parsed.model_run_id):
                raise BackendUnavailable("Backend model run identity is invalid.")
            if operation != "health" and (not 0 <= parsed.decision_threshold <= 1
                    or parsed.alert != (parsed.failure_probability >= parsed.decision_threshold)):
                raise BackendUnavailable("Backend prediction decision is inconsistent.")
            if pinned:
                identity = getattr(self.config, backend).model_dump()
                if backend == "challenger" and isinstance(self.config, FinalCanaryConfig):
                    identity["promotion_id"] = self.config.promotion_id
                if operation == "health":
                    identity.pop("decision_threshold")
                if any(body.get(key) != value for key, value in identity.items()):
                    raise IdentityMismatch("Backend identity does not match the pinned canary deployment.")
            outcome = "success"
            result = parsed.model_dump(exclude_none=True)
            if backend == "challenger":
                result.update(self.config.challenger.model_dump(exclude={"decision_threshold"}))
                if isinstance(self.config, FinalCanaryConfig):
                    result["promotion_id"] = self.config.promotion_id
            return result, document
        except (httpx.HTTPError, ValueError, TypeError) as error:
            if isinstance(error, BackendUnavailable):
                raise
            raise BackendUnavailable("Backend request or response failed validation.") from error
        finally:
            self.metrics.calls.labels(backend, operation, outcome).inc()
            self.metrics.latency.labels(backend, operation, outcome).observe(perf_counter() - start)

    def disable(self, reason: str) -> None:
        if self.disabled_reason is None:
            self.disabled_reason = reason
            self.metrics.enabled.set(0)

    def check_challenger(self) -> str | None:
        try:
            self.call("champion", "health", pinned=True)
        except BackendUnavailable:
            return "champion_unverified"
        try:
            self.call("challenger", "health", pinned=True)
        except IdentityMismatch:
            return "challenger_identity_mismatch"
        except BackendUnavailable:
            return "challenger_unavailable"
        return None

    def health(self) -> dict:
        try:
            champion = self.call("champion", "health")
        except BackendUnavailable as error:
            with self.lock:
                self.disable("champion_unverified")
            raise HTTPException(status_code=503, detail="Champion is unavailable.") from error
        with self.lock:
            if self.config.percentage and not self.disabled_reason:
                reason = self.check_challenger()
                if reason:
                    self.disable(reason)
            result = {"status": "ready", "champion": champion, "challenger": self.config.challenger.model_dump(),
                      "configured_percentage": self.config.percentage,
                      "challenger_enabled": bool(self.config.percentage and not self.disabled_reason),
                      "disabled_reason": self.disabled_reason}
            if isinstance(self.config, FinalCanaryConfig):
                result["promotion_id"] = self.config.promotion_id
            return result

    def explanation(self, document: dict, prediction: CanaryPrediction) -> Explanation | None:
        """Accept only an explanation that reproduces the prediction in the same backend response."""
        try:
            explanation = Explanation.model_validate(document.get("explanation"), strict=True)
        except ValueError:
            return None
        contributions = [item.contribution for item in explanation.contributions]
        if (reconstructs_margin(explanation.base_margin, contributions, explanation.raw_margin)
                and matches_score(explanation.raw_margin, prediction.failure_probability)):
            return explanation
        return None

    def anomaly(self, payload: PredictionRequest) -> AnomalyResponse | None:
        """Score the benchmark reference detector. A failure here never changes model routing."""
        start, outcome = perf_counter(), "error"
        try:
            response = self.post("champion", "detect-anomaly", payload)
            response.raise_for_status()
            result = AnomalyResponse.model_validate(response.json(), strict=True)
            outcome = "success"
            return result
        except (httpx.HTTPError, HTTPException, ValueError, TypeError):
            return None
        finally:
            self.metrics.calls.labels("champion", "detect-anomaly", outcome).inc()
            self.metrics.latency.labels("champion", "detect-anomaly", outcome).observe(perf_counter() - start)

    def serve(self, payload: PredictionRequest, request_id: str, operation: str) -> tuple[CanaryPrediction, dict]:
        """Route one request and return the prediction with the response of the backend that served it."""
        assigned = assigned_route(request_id, self.config.percentage)
        self.metrics.assignments.labels(assigned).inc()
        result = None
        document = {}
        fallback = None
        if assigned == "challenger":
            with self.lock:
                if not self.disabled_reason:
                    reason = self.check_challenger()
                    if reason:
                        self.disable(reason)
                    else:
                        try:
                            result, document = self.exchange("challenger", operation, payload, pinned=True)
                        except IdentityMismatch:
                            self.disable("challenger_identity_mismatch")
                        except BackendUnavailable:
                            self.disable("challenger_unavailable")
                        if result is not None:
                            try:
                                self.call("champion", "health", pinned=True)
                            except BackendUnavailable:
                                self.disable("champion_unverified")
                                result = None
                fallback = self.disabled_reason
        route = "challenger" if result is not None else "champion"
        if fallback:
            self.metrics.fallbacks.labels(fallback).inc()
        if result is None:
            try:
                result, document = self.exchange("champion", operation, payload)
            except BackendUnavailable as error:
                with self.lock:
                    self.disable("champion_unverified")
                self.metrics.errors.inc()
                raise HTTPException(status_code=503, detail="Champion prediction is unavailable.") from error
            result["model_source"] = "benchmark"
        self.metrics.predictions.labels(route).inc()
        if result["alert"]:
            self.metrics.alerts.labels(route).inc()
        return CanaryPrediction(**result, request_id=request_id, assigned_route=assigned, served_route=route,
                                fallback_reason=fallback), document


def create_app(config: CanaryConfig | None = None, transport: httpx.BaseTransport | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.security = AccessPolicy.from_environment()
        client_headers()
        if config is None:
            raw = json.loads(os.environ["MACHINEGUARD_CANARY_CONFIG"])
            schema = FinalCanaryConfig if "promotion_id" in raw else CanaryConfig
            selected = schema.model_validate(raw)
        else:
            selected = config
        if selected.percentage == 100 and not isinstance(selected, FinalCanaryConfig):
            raise ValueError("Full serving requires a pinned final production promotion.")
        metrics = CanaryMetrics(selected.percentage)
        with httpx.Client(timeout=5.0, transport=transport, trust_env=False) as client:
            router = CanaryRouter(selected, client, metrics)
            router.call("champion", "health", pinned=True)
            if selected.percentage and router.check_challenger():
                raise RuntimeError("The approved staging backend is not ready for canary traffic.")
            store = CanaryFeedbackStore(Path(os.getenv("MACHINEGUARD_CANARY_DB", "canary/events.sqlite3")))
            store.initialize()
            app.state.rollout_id = store.open_rollout(selected.model_dump())
            app.state.feedback = store
            app.state.router = router
            yield

    app = FastAPI(title="MachineGuard AI Canary", version=__version__, lifespan=lifespan)
    app.add_middleware(
        SecurityMiddleware,
        on_reject=lambda scope, reason: scope["app"].state.router.metrics.rejections.labels(reason).inc(),
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]})

    @app.exception_handler(sqlite3.Error)
    async def journal_unavailable(_request: Request, _error: sqlite3.Error):
        return JSONResponse(status_code=503, content={"detail": "The canary prediction journal is unavailable."})

    @app.exception_handler(PredictionNotFound)
    async def not_found(_request: Request, error: PredictionNotFound):
        return JSONResponse(status_code=404, content={"detail": str(error)})

    @app.exception_handler(FeedbackConflict)
    async def conflict(_request: Request, error: FeedbackConflict):
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.get("/health")
    def health(request: Request) -> dict:
        return {**request.app.state.router.health(), "rollout_id": request.app.state.rollout_id}

    def serve(payload: PredictionRequest, request: Request, request_id: str | None,
              operation: str) -> tuple[CanaryPrediction, dict]:
        """Route and journal one attempt. The journal stores the prediction without its explanation."""
        if request_id is not None and not re.fullmatch(REQUEST_ID, request_id):
            raise HTTPException(status_code=422, detail="Invalid request ID.")
        state = request.app.state
        request_id = request_id or uuid4().hex
        event_id = state.feedback.begin(state.rollout_id, request_id, assigned_route(request_id, state.router.config.percentage), payload)
        started = perf_counter()
        try:
            prediction, document = state.router.serve(payload, request_id, operation)
        except Exception as error:
            state.feedback.finish(event_id, (perf_counter() - started) * 1000,
                                  error="backend_unavailable" if isinstance(error, HTTPException) else "internal_error")
            raise
        result = prediction.model_copy(update={"rollout_id": state.rollout_id, "canary_event_id": event_id})
        state.feedback.finish(event_id, (perf_counter() - started) * 1000, prediction=result.model_dump(exclude_none=True))
        return result, document

    @app.post("/predict", response_model_exclude_none=True)
    def predict(payload: PredictionRequest, request: Request, request_id: RequestIdHeader = None) -> CanaryPrediction:
        return serve(payload, request, request_id, "predict")[0]

    @app.post("/analyze", response_model_exclude_none=True)
    def analyze(payload: PredictionRequest, request: Request, request_id: RequestIdHeader = None) -> CanaryAnalysis:
        prediction, document = serve(payload, request, request_id, "analyze")
        router = request.app.state.router
        explanation, anomaly = router.explanation(document, prediction), router.anomaly(payload)
        return CanaryAnalysis(
            prediction=prediction, explanation=explanation, anomaly=anomaly,
            explanation_error=None if explanation else EXPLANATION_UNAVAILABLE,
            anomaly_error=None if anomaly else DETECTOR_UNAVAILABLE,
        )

    @app.get("/rollouts")
    def rollouts(request: Request, limit: Annotated[int, Query(ge=1, le=100)] = 20,
                 offset: Annotated[int, Query(ge=0, le=2**63-1)] = 0) -> dict:
        return request.app.state.feedback.rollouts(limit, offset)

    @app.get("/rollouts/{rollout_id}/predictions")
    def history(rollout_id: Annotated[str, ApiPath(pattern=RUN_ID)], request: Request,
                limit: Annotated[int, Query(ge=1, le=100)] = 20,
                offset: Annotated[int, Query(ge=0, le=2**63-1)] = 0) -> dict:
        return request.app.state.feedback.history(rollout_id, limit, offset)

    @app.post("/predictions/{canary_event_id}/feedback")
    def label(canary_event_id: Annotated[str, ApiPath(pattern=RUN_ID)], payload: FeedbackRequest, request: Request) -> dict:
        return request.app.state.feedback.label(canary_event_id, payload)

    @app.get("/metrics", include_in_schema=False)
    def scrape(request: Request):
        return Response(generate_latest(request.app.state.router.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
