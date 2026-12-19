"""Serve predictions from a verified local MLflow artifact."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api.metrics import ApiMetrics
from src.api.schemas import HealthResponse, PredictionRequest, PredictionResponse
from src.models.artifacts import ModelArtifact, load_serving_artifact
from src.models.deployment import ModelSelection, verify_registry_binding
from src.track_experiment import tracking_uri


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
        try:
            yield
        finally:
            del app.state.artifact
            del app.state.selection

    app = FastAPI(title="MachineGuard AI", lifespan=lifespan)
    metrics = ApiMetrics()

    @app.middleware("http")
    async def observe_requests(request: Request, call_next) -> Response:
        route = request.url.path
        if route not in ("/health", "/predict"):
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

    @app.get("/health", response_model_exclude_none=True)
    def health(request: Request) -> HealthResponse:
        selection: ModelSelection = request.app.state.selection
        return HealthResponse(status="ready", model_run_id=selection.run_id, model_version=selection.model_version)

    @app.post("/predict", response_model_exclude_none=True)
    def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
        artifact: ModelArtifact = request.app.state.artifact
        probability = float(artifact.pipeline.predict_proba(payload.to_model_input())[0, 1])
        prediction = PredictionResponse(
            failure_probability=probability,
            alert=probability >= artifact.threshold,
            decision_threshold=artifact.threshold,
            model_run_id=request.app.state.selection.run_id,
            model_version=request.app.state.selection.model_version,
        )
        if prediction.alert:
            metrics.alerts.inc()
        return prediction

    return app


app = create_app()
