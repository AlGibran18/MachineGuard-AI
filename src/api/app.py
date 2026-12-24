"""Serve predictions from a verified local MLflow artifact."""

import os
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Path as ApiPath, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src import __version__
from src.anomaly.artifacts import load_reference_detector
from src.api.analysis import analyze_batch, detect, explain, logger
from src.api.deployment import describe_deployment, served_model, source_promotions, version_detail
from src.api.metrics import ApiMetrics
from src.api.schemas import (
    DETECTOR_UNAVAILABLE, DRIFT_UNAVAILABLE, EXPLANATION_UNAVAILABLE, OTHER_MODEL, REGISTRY_UNAVAILABLE,
    GUEST_BATCH_ROWS, AnalysisResponse, AnomalyResponse, BatchItem, BatchRequest, BatchResponse, DeploymentResponse, DriftReport,
    ExplainedPrediction, FeedbackRequest, HealthResponse, MachineId, MachineStatus, PredictionDetail, PredictionHistory,
    PredictionRecord, PredictionRequest, PredictionResponse, QualityReport, Source, SourcePromotion, VersionDetail,
)
from src.api.security import GUEST_PATHS, AccessPolicy, SecurityMiddleware
from src.models.artifacts import ModelArtifact, load_serving_artifact
from src.models.deployment import ModelSelection, verify_registry_binding
from src.monitoring.feedback import FeedbackConflict, FeedbackStore, PredictionNotFound
from src.monitoring.live_drift import WINDOW_PREDICTIONS, DriftMonitor, load_drift_reference
from src.track_experiment import tracking_uri


OBSERVED_ROUTES = ("/health", "/predict", "/analyze", "/analyze/batch", "/explain", "/detect-anomaly")


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.security = AccessPolicy.from_environment()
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
        try:
            if app.state.detector is None:
                raise ValueError("The drift reference belongs to the anomaly detector run.")
            app.state.drift = DriftMonitor(load_drift_reference(client, app.state.detector.run_id), app.state.artifact)
        except (OSError, ValueError, KeyError, TypeError, MlflowException) as error:
            logger.warning("Drift monitoring is unavailable. %s", error)
            app.state.drift = None
        app.state.store = store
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
            del app.state.drift
            del app.state.store
            del app.state.feedback
            del app.state.security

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

    # The last middleware runs first, so rejected requests stay out of the request and latency metrics.
    app.add_middleware(
        SecurityMiddleware, on_reject=lambda _scope, reason: metrics.rejections.labels(reason).inc(), guest_paths=GUEST_PATHS,
    )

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

    @app.get("/registry/versions/{version}")
    def registry_version(
        version: Annotated[str, ApiPath(pattern=r"^[1-9][0-9]{0,8}$")], request: Request,
    ) -> VersionDetail:
        try:
            detail = version_detail(request.app.state.registry_client, version)
        except (OSError, ValueError, MlflowException) as error:
            logger.warning("Registry version %s could not be read. %s", version, error)
            raise HTTPException(status_code=503, detail=REGISTRY_UNAVAILABLE) from error
        if detail is None:
            raise HTTPException(status_code=404, detail="Registry version was not found.")
        return detail

    @app.get("/promotions")
    def promotions(request: Request) -> list[SourcePromotion]:
        try:
            return source_promotions(request.app.state.registry_client, request.app.state.store)
        except (OSError, MlflowException, sqlite3.Error) as error:
            logger.warning("Promotion state could not be read. %s", error)
            raise HTTPException(status_code=503, detail=REGISTRY_UNAVAILABLE) from error

    @app.get("/drift")
    def drift(request: Request) -> DriftReport:
        """Compare the newest predictions of the served model with its training data."""
        state = request.app.state
        if state.drift is None:
            raise HTTPException(status_code=503, detail=DRIFT_UNAVAILABLE)
        run_id = state.selection.run_id
        return state.drift.report(state.feedback.history(WINDOW_PREDICTIONS, 0, model_run_id=run_id).items)

    def score(payload: PredictionRequest, request: Request) -> PredictionResponse:
        artifact: ModelArtifact = request.app.state.artifact
        return decide(float(artifact.pipeline.predict_proba(payload.to_model_input())[0, 1]), request)

    def decide(probability: float, request: Request) -> PredictionResponse:
        artifact: ModelArtifact = request.app.state.artifact
        return PredictionResponse(
            failure_probability=probability,
            alert=probability >= artifact.threshold,
            decision_threshold=artifact.threshold,
            model_run_id=request.app.state.selection.run_id,
            model_version=request.app.state.selection.model_version,
        )

    def record(
        payload: PredictionRequest, request: Request, prediction: PredictionResponse, anomaly: AnomalyResponse | None = None,
        source: str = "api", machine_id: str | None = None,
    ) -> PredictionResponse:
        prediction = request.app.state.feedback.record(payload, prediction, anomaly, source, machine_id)
        if prediction.alert:
            metrics.alerts.inc()
        return prediction

    def check_guest(request: Request, save: bool, rows: int = 1) -> None:
        """Keep the requests of public visitors small and out of the prediction history."""
        if not getattr(request.state, "guest", False):
            return
        if save:
            raise HTTPException(status_code=403, detail="A guest key cannot store results. Send save as false.")
        if rows > GUEST_BATCH_ROWS:
            raise HTTPException(status_code=413, detail=f"A guest key can analyze up to {GUEST_BATCH_ROWS} rows at once.")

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
    def analyze(
        payload: PredictionRequest, request: Request, source: Source = "api", machine_id: MachineId | None = None,
        save: bool = True,
    ) -> AnalysisResponse:
        """Analyze one observation. The source and machine name label the stored prediction and never reach the model."""
        check_guest(request, save)
        prediction = score(payload, request)
        explanation = explain(request.app.state.artifact, payload, prediction.failure_probability)
        detector = request.app.state.detector
        anomaly = detect(detector, payload) if detector is not None else None
        return AnalysisResponse(
            prediction=record(payload, request, prediction, anomaly, source, machine_id) if save else prediction,
            explanation=explanation,
            explanation_error=None if explanation else EXPLANATION_UNAVAILABLE,
            anomaly=anomaly,
            anomaly_error=None if anomaly else DETECTOR_UNAVAILABLE,
        )

    @app.post("/analyze/batch")
    def analyze_many(payload: BatchRequest, request: Request) -> BatchResponse:
        """Analyze up to 500 observations. Results enter the prediction history only when requested."""
        state = request.app.state
        rows = payload.observations
        check_guest(request, payload.save, len(rows))
        results = analyze_batch(state.artifact, state.detector, rows)
        predictions = [decide(probability, request) for probability, _, _ in results]
        if payload.save:
            predictions = state.feedback.record_many([
                (row, prediction, anomaly, row.machine_id)
                for row, prediction, (_, anomaly, _) in zip(rows, predictions, results, strict=True)
            ], "csv")
            metrics.alerts.inc(sum(prediction.alert for prediction in predictions))
        reference = results[0][1]
        return BatchResponse(
            model_run_id=state.selection.run_id, model_version=state.selection.model_version,
            decision_threshold=state.artifact.threshold, saved=payload.save,
            anomaly_threshold=reference and reference.anomaly_threshold, detector_version=reference and reference.detector_version,
            items=[BatchItem(
                failure_probability=prediction.failure_probability, alert=prediction.alert, leading=leading,
                anomaly_score=anomaly and anomaly.anomaly_score, is_anomaly=anomaly and anomaly.is_anomaly,
                prediction_id=prediction.prediction_id,
            ) for prediction, (_, anomaly, leading) in zip(predictions, results, strict=True)],
        )

    @app.get("/machines")
    def machines(request: Request) -> list[MachineStatus]:
        """List the simulated machines with their newest prediction and recent scores."""
        return request.app.state.feedback.machines()

    @app.get("/predictions")
    def prediction_history(
        request: Request, limit: Annotated[int, Query(ge=1, le=100)] = 20, offset: Annotated[int, Query(ge=0, le=2**63-1)] = 0,
        alert: bool | None = None, anomaly: Literal["flagged", "in_range", "not_checked"] | None = None,
        outcome: Literal["missing", "recorded", "failure", "no_failure"] | None = None,
        date_from: date | None = None, date_to: date | None = None, source: Source | None = None,
        machine_id: MachineId | None = None,
    ) -> PredictionHistory:
        """List predictions from the newest. Filters combine, and the inclusive dates use UTC."""
        return request.app.state.feedback.history(
            limit, offset, alert=alert, anomaly=anomaly, outcome=outcome, date_from=date_from, date_to=date_to,
            source=source, machine_id=machine_id,
        )

    @app.get("/predictions/{prediction_id}")
    def prediction_detail(
        prediction_id: Annotated[str, ApiPath(pattern=r"^[a-f0-9]{32}$")], request: Request,
    ) -> PredictionDetail:
        """Explain a stored prediction only when the loaded model made it and reproduces its score."""
        state = request.app.state
        try:
            prediction = state.feedback.get(prediction_id)
        except PredictionNotFound as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        if prediction.model_run_id != state.selection.run_id:
            return PredictionDetail(**prediction.model_dump(), explanation_error=OTHER_MODEL)
        explanation = explain(state.artifact, prediction.readings, prediction.failure_probability)
        return PredictionDetail(
            **prediction.model_dump(), explanation=explanation,
            explanation_error=None if explanation else EXPLANATION_UNAVAILABLE,
        )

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
