"""Serve predictions from a verified local MLflow artifact."""

import os
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path as ApiPath, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src import __version__
from src.anomaly.artifacts import load_reference_detector
from src.api.analysis import detect, explain, logger
from src.api.deployment import describe_deployment, served_model
from src.api.metrics import ApiMetrics
from src.api.schemas import (
    DETECTOR_UNAVAILABLE, EXPLANATION_UNAVAILABLE, AnalysisResponse, AnomalyResponse, DeploymentResponse,
    ExplainedPrediction, FeedbackRequest, HealthResponse, PredictionHistory, PredictionRecord, PredictionRequest, PredictionResponse,
    QualityReport,
)
from src.models.artifacts import ModelArtifact, load_serving_artifact
from src.models.deployment import ModelSelection, verify_registry_binding
from src.monitoring.feedback import FeedbackConflict, FeedbackStore, PredictionNotFound
from src.track_experiment import tracking_uri


OBSERVED_ROUTES = ("/health", "/predict", "/analyze", "/explain", "/detect-anomaly")


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        run_id = os.environ.get("MACHINEGUARD_MODEL_RUN_ID", "").strip()
        try:
            if run_id:
                selection = ModelSelection(
                    run_id, os.getenv("MACHINEGUARD_MODEL_VERSION") or None,
                    os.getenv("MACHINEGUARD_GATE_EVIDENCE") or None,
                )
            else:
                marker = os.getenv("MACHINEGUARD_MODEL_SELECTION_PATH")
                if not marker:
                    raise ValueError("Set MACHINEGUARD_MODEL_RUN_ID to a verified MLflow run ID.")
                selection = ModelSelection.from_text(Path(marker).read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as error:
            raise RuntimeError(f"Could not read the selected model. {error}") from error
        store = Path(os.environ.get("MACHINEGUARD_MLFLOW_STORE", "mlruns"))
        if not (store / "tracking.db").is_file():
            raise RuntimeError(f"MLflow database is missing from {store}. Record a verified run first.")

        try:
            client = MlflowClient(tracking_uri=tracking_uri(store))
            run = client.get_run(selection.run_id)
            verify_registry_binding(client, selection, run)
            app.state.artifact = load_serving_artifact(client, run)
        except (OSError, ValueError, KeyError, TypeError, MlflowException) as error:
            raise RuntimeError(f"Could not load verified MLflow run {selection.run_id}. {error}") from error
        app.state.selection = selection
        app.state.registry_client = client
        app.state.served_model = served_model(run, selection, app.state.artifact.threshold)
        try:
            app.state.detector = load_reference_detector(client)
        except (OSError, ValueError, KeyError, TypeError, MlflowException) as error:
            # The detector is independent of the classifier, so failure predictions stay available.
            logger.warning("Anomaly detection is unavailable. %s", error)
            app.state.detector = None
        feedback = FeedbackStore(Path(os.getenv("MACHINEGUARD_PREDICTION_DB", str(store / "predictions.sqlite3"))))
        try:
            feedback.initialize()
        except (OSError, sqlite3.Error) as error:
            raise RuntimeError(f"Could not initialize prediction history. {error}") from error
        app.state.feedback = feedback
        try:
            yield
        finally:
            del app.state.artifact
            del app.state.selection
            del app.state.registry_client
            del app.state.served_model
            del app.state.detector
            del app.state.feedback

    app = FastAPI(title="MachineGuard AI", version=__version__, lifespan=lifespan)
    metrics = ApiMetrics()

    @app.middleware("http")
    async def observe_requests(request: Request, call_next) -> Response:
        route = request.url.path
        if route not in OBSERVED_ROUTES:
            return await call_next(request)

        started = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            metrics.observe(route, 500, perf_counter() - started)
            raise
        metrics.observe(route, response.status_code, perf_counter() - started)
        return response

    @app.get("/metrics", include_in_schema=False)
    def scrape_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
        # Skip the rejected values, which can include non-finite numbers.
        details = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.exception_handler(sqlite3.Error)
    async def history_unavailable(_request: Request, _error: sqlite3.Error) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "Prediction history is temporarily unavailable."})

    @app.get("/health", response_model_exclude_none=True)
    def health(request: Request) -> HealthResponse:
        selection: ModelSelection = request.app.state.selection
        return HealthResponse(status="ready", model_run_id=selection.run_id, model_version=selection.model_version)

    @app.get("/deployment")
    def deployment(request: Request) -> DeploymentResponse:
        state = request.app.state
        return describe_deployment(state.registry_client, state.served_model, state.detector)

    def score(payload: PredictionRequest, request: Request) -> PredictionResponse:
        artifact: ModelArtifact = request.app.state.artifact
        probability = float(artifact.pipeline.predict_proba(payload.to_model_input())[0, 1])
        return PredictionResponse(
            failure_probability=probability,
            alert=probability >= artifact.threshold,
            decision_threshold=artifact.threshold,
            model_run_id=request.app.state.selection.run_id,
            model_version=request.app.state.selection.model_version,
        )

    def record(
        payload: PredictionRequest, request: Request, prediction: PredictionResponse, anomaly: AnomalyResponse | None = None,
    ) -> PredictionResponse:
        prediction = request.app.state.feedback.record(payload, prediction, anomaly)
        if prediction.alert:
            metrics.alerts.inc()
        return prediction

    @app.post("/predict", response_model_exclude_none=True)
    def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
        return record(payload, request, score(payload, request))

    @app.post("/detect-anomaly")
    def detect_anomaly(payload: PredictionRequest, request: Request) -> AnomalyResponse:
        if request.app.state.detector is None:
            raise HTTPException(status_code=503, detail=DETECTOR_UNAVAILABLE)
        return detect(request.app.state.detector, payload)

    @app.post("/explain", response_model_exclude_none=True)
    def explain_prediction(payload: PredictionRequest, request: Request) -> ExplainedPrediction:
        prediction = score(payload, request)
        explanation = explain(request.app.state.artifact, payload, prediction.failure_probability)
        if explanation is None:
            raise HTTPException(status_code=503, detail=EXPLANATION_UNAVAILABLE)
        return ExplainedPrediction(**prediction.model_dump(), explanation=explanation)

    @app.post("/analyze", response_model_exclude_none=True)
    def analyze(payload: PredictionRequest, request: Request) -> AnalysisResponse:
        prediction = score(payload, request)
        explanation = explain(request.app.state.artifact, payload, prediction.failure_probability)
        detector = request.app.state.detector
        anomaly = detect(detector, payload) if detector is not None else None
        return AnalysisResponse(
            prediction=record(payload, request, prediction, anomaly),
            explanation=explanation,
            explanation_error=None if explanation else EXPLANATION_UNAVAILABLE,
            anomaly=anomaly,
            anomaly_error=None if anomaly else DETECTOR_UNAVAILABLE,
        )

    @app.get("/predictions")
    def prediction_history(
        request: Request, limit: Annotated[int, Query(ge=1, le=100)] = 20, offset: Annotated[int, Query(ge=0, le=2**63-1)] = 0,
    ) -> PredictionHistory:
        return request.app.state.feedback.history(limit, offset)

    @app.post("/predictions/{prediction_id}/feedback")
    def record_feedback(
        prediction_id: Annotated[str, ApiPath(pattern=r"^[a-f0-9]{32}$")], payload: FeedbackRequest, request: Request,
    ) -> PredictionRecord:
        try:
            return request.app.state.feedback.label(prediction_id, payload)
        except PredictionNotFound as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except FeedbackConflict as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.get("/feedback/quality")
    def model_quality(request: Request) -> QualityReport:
        return request.app.state.feedback.quality()

    return app


app = create_app()
