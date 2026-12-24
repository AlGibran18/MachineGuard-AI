"""Serve an approved feedback model on an isolated, pinned staging API."""

import json
import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src import __version__
from src.api.analysis import explain
from src.api.schemas import (
    EXPLANATION_UNAVAILABLE, Explanation, HealthResponse, ModelAnalysis, PredictionRequest, PredictionResponse,
)
from src.api.security import AccessPolicy, SecurityMiddleware
from src.evaluate_shadow import score_observation
from src.final_promotion import load_production_model, production_identity, verify_live_production
from src.model_registry import registry_lock
from src.staging_deployment import load_approved_model, staging_identity, verify_live_approval
from src.track_experiment import tracking_uri


class StagingHealth(HealthResponse):
    registry_model: str
    model_source: str
    approval_run_id: str
    deployment_id: str
    promotion_id: str | None = None


class StagingPrediction(PredictionResponse):
    registry_model: str
    model_source: str
    approval_run_id: str
    deployment_id: str
    promotion_id: str | None = None


class StagingExplanation(StagingPrediction):
    explanation: Explanation


class StagingAnalysis(ModelAnalysis):
    prediction: StagingPrediction


def create_app(*, production: bool = False) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.security = AccessPolicy.from_environment()
        try:
            source = os.environ["MACHINEGUARD_STAGING_SOURCE"]
            expected = json.loads(os.environ["MACHINEGUARD_STAGING_SELECTION"])
            if not isinstance(expected, dict):
                raise ValueError("An exact approved staging selection is required.")
            store = Path(os.getenv("MACHINEGUARD_STAGING_STORE", "mlruns")).resolve()
            snapshots = Path(os.getenv("MACHINEGUARD_STAGING_SNAPSHOTS", "feedback/snapshots"))
            benchmark = Path(os.getenv("MACHINEGUARD_STAGING_DATA", "data/raw/ai4i2020.csv"))
            loader = load_production_model if production else load_approved_model
            selection, artifact = loader(store, snapshots, benchmark, source, expected=expected,
                                         allow_demo=os.getenv("MACHINEGUARD_STAGING_ALLOW_DEMO") == "1")
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, MlflowException) as error:
            raise RuntimeError(f"Could not load the approved staging model. {error}") from error
        app.state.store = store
        app.state.client = MlflowClient(tracking_uri=tracking_uri(store))
        app.state.selection = selection
        app.state.artifact = artifact
        app.state.identity = production_identity(selection) if production else staging_identity(selection)
        yield

    title = "MachineGuard AI Production" if production else "MachineGuard AI Staging"
    app = FastAPI(title=title, version=__version__, lifespan=lifespan)
    app.add_middleware(SecurityMiddleware)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError):
        details = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.exception_handler(sqlite3.Error)
    async def registry_unavailable(_request: Request, _error: sqlite3.Error):
        return JSONResponse(status_code=503, content={"detail": "The staging registry is temporarily unavailable."})

    def check_approval(request: Request) -> None:
        state = request.app.state
        try:
            verifier = verify_live_production if production else verify_live_approval
            verifier(state.client, state.store, state.identity["model_source"], state.selection)
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, MlflowException) as error:
            raise HTTPException(status_code=503, detail="The pinned production release is no longer available." if production
                                else "The pinned staging approval is no longer available.") from error

    @app.get("/health", response_model_exclude_none=True)
    def health(request: Request) -> StagingHealth:
        with registry_lock(request.app.state.store):
            check_approval(request)
            return StagingHealth(status="ready", **request.app.state.identity)

    def score(payload: PredictionRequest, request: Request) -> StagingPrediction:
        """Score with the pinned model. Callers hold the registry lock after checking the approval."""
        artifact = request.app.state.artifact
        probability = score_observation(artifact, payload.to_model_input())
        return StagingPrediction(failure_probability=probability, alert=probability >= artifact.threshold,
                                 decision_threshold=artifact.threshold, **request.app.state.identity)

    @app.post("/predict", response_model_exclude_none=True)
    def predict(payload: PredictionRequest, request: Request) -> StagingPrediction:
        with registry_lock(request.app.state.store):
            check_approval(request)
            return score(payload, request)

    @app.post("/explain", response_model_exclude_none=True)
    def explain_prediction(payload: PredictionRequest, request: Request) -> StagingExplanation:
        with registry_lock(request.app.state.store):
            check_approval(request)
            prediction = score(payload, request)
            explanation = explain(request.app.state.artifact, payload, prediction.failure_probability)
        if explanation is None:
            raise HTTPException(status_code=503, detail=EXPLANATION_UNAVAILABLE)
        return StagingExplanation(**prediction.model_dump(), explanation=explanation)

    @app.post("/analyze", response_model_exclude_none=True)
    def analyze(payload: PredictionRequest, request: Request) -> StagingAnalysis:
        with registry_lock(request.app.state.store):
            check_approval(request)
            prediction = score(payload, request)
            explanation = explain(request.app.state.artifact, payload, prediction.failure_probability)
        return StagingAnalysis(prediction=prediction, explanation=explanation,
                               explanation_error=None if explanation else EXPLANATION_UNAVAILABLE)

    return app


app = create_app()
