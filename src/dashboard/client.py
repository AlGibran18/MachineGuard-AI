"""Read analyses, prediction history, and deployment state from the configured MachineGuard services."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import httpx
from prometheus_client.parser import text_string_to_metric_families

from src.api.schemas import (
    AnalysisResponse, DeploymentResponse, FeedbackRequest, HealthResponse, PredictionHistory, PredictionRecord, QualityReport,
)


FIELD_LABELS = {
    "machine_type": "Product type",
    "air_temperature_k": "Air temperature",
    "process_temperature_k": "Process temperature",
    "rotational_speed_rpm": "Rotational speed",
    "torque_nm": "Torque",
    "tool_wear_min": "Tool wear",
}


MODEL_ROUTES = ("/analyze", "/predict", "/explain", "/detect-anomaly")
# Optional services on the Compose network. They run only with their own Compose profile.
STAGES = (
    ("Staging", "Approved candidate", "MACHINEGUARD_STAGING_URL"),
    ("Canary gateway", "Gradual traffic", "MACHINEGUARD_CANARY_URL"),
    ("Production", "Final promoted model", "MACHINEGUARD_PRODUCTION_URL"),
)
STAGE_TIMEOUT_SECONDS = 4.0


@dataclass(frozen=True)
class RouteMetrics:
    route: str
    requests: int
    rejected: int
    errors: int
    mean_ms: float | None


@dataclass(frozen=True)
class ServiceStatus:
    stage: str
    purpose: str
    status: str
    color: str
    detail: str
    model_run_id: str | None = None


class DashboardAPIError(Exception):
    """A user-facing error from the dashboard's API connection."""


def create_client() -> httpx.Client:
    try:
        url = httpx.URL(os.getenv("MACHINEGUARD_API_URL", "http://127.0.0.1:8000"))
    except httpx.InvalidURL as error:
        raise DashboardAPIError("Set MACHINEGUARD_API_URL to a valid HTTP or HTTPS URL.") from error
    if url.scheme not in ("http", "https") or not url.host:
        raise DashboardAPIError("Set MACHINEGUARD_API_URL to a valid HTTP or HTTPS URL.")
    return httpx.Client(base_url=url, timeout=5.0)


def _rejected_fields(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return ""
    details = body.get("detail") if isinstance(body, dict) else None
    if not isinstance(details, list):
        return ""
    labels = []
    for error in details:
        location = error.get("loc") if isinstance(error, dict) else None
        if isinstance(location, list) and location and isinstance(location[-1], str):
            label = FIELD_LABELS.get(location[-1])
            if label and label not in labels:
                labels.append(label)
    return ", ".join(labels)


def check_health(client: httpx.Client) -> HealthResponse:
    try:
        response = client.get("/health")
        response.raise_for_status()
        return HealthResponse.model_validate(response.json(), strict=True)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
        raise DashboardAPIError("The prediction API is unavailable. Check that FastAPI is running, then refresh.") from error


def analyze(client: httpx.Client, readings: dict[str, str | int | float]) -> AnalysisResponse:
    """Request the prediction, its explanation, and the anomaly result in one call."""
    try:
        response = client.post("/analyze", json=readings)
    except httpx.TimeoutException as error:
        raise DashboardAPIError("The prediction request timed out. Try again.") from error
    except (httpx.RequestError, httpx.InvalidURL) as error:
        raise DashboardAPIError("Cannot reach the prediction API. Check that FastAPI is running, then try again.") from error

    if response.status_code == 422:
        fields = _rejected_fields(response)
        message = f"Check the readings for {fields}." if fields else "Check the six input readings."
        raise DashboardAPIError(f"The API rejected the readings. {message}")
    try:
        response.raise_for_status()
        return AnalysisResponse.model_validate(response.json(), strict=True)
    except httpx.HTTPStatusError as error:
        raise DashboardAPIError(f"The prediction API returned HTTP {response.status_code}. Try again.") from error
    except ValueError as error:
        raise DashboardAPIError("The prediction API returned an unexpected response.") from error


def prediction_history(client: httpx.Client, limit: int, offset: int) -> PredictionHistory:
    try:
        response = client.get("/predictions", params={"limit": limit, "offset": offset}).raise_for_status()
        return PredictionHistory.model_validate(response.json(), strict=True)
    except (httpx.HTTPError, ValueError) as error:
        raise DashboardAPIError("Prediction history is unavailable. Refresh and try again.") from error


def quality_report(client: httpx.Client) -> QualityReport:
    try:
        response = client.get("/feedback/quality").raise_for_status()
        return QualityReport.model_validate(response.json(), strict=True)
    except (httpx.HTTPError, ValueError) as error:
        raise DashboardAPIError("Feedback quality results are unavailable. Refresh and try again.") from error


def submit_feedback(client: httpx.Client, prediction_id: str, feedback: FeedbackRequest) -> PredictionRecord:
    try:
        response = client.post(f"/predictions/{prediction_id}/feedback", json=feedback.model_dump())
        if response.status_code == 409:
            raise DashboardAPIError("A different outcome is already recorded for this prediction. Refresh the history.")
        if response.status_code == 404:
            raise DashboardAPIError("This prediction was not found. Refresh the history.")
        response.raise_for_status()
        return PredictionRecord.model_validate(response.json(), strict=True)
    except (httpx.HTTPError, ValueError) as error:
        raise DashboardAPIError("Could not save the feedback. Try again.") from error


def deployment(client: httpx.Client) -> DeploymentResponse:
    try:
        response = client.get("/deployment").raise_for_status()
        return DeploymentResponse.model_validate(response.json(), strict=True)
    except (httpx.HTTPError, ValueError) as error:
        raise DashboardAPIError("Deployment details are unavailable. Refresh and try again.") from error


def service_metrics(client: httpx.Client) -> list[RouteMetrics]:
    """Summarize the Prometheus counters of the model routes since the API started."""
    try:
        text = client.get("/metrics").raise_for_status().text
        samples = [sample for family in text_string_to_metric_families(text) for sample in family.samples]
    except (httpx.HTTPError, ValueError) as error:
        raise DashboardAPIError("API metrics are unavailable. Refresh and try again.") from error

    def total(name: str, route: str, statuses: str = "") -> float:
        return sum(sample.value for sample in samples if sample.name == name and sample.labels.get("route") == route
                   and sample.labels.get("status", "").startswith(statuses))

    routes = []
    for route in MODEL_ROUTES:
        count = total("machineguard_http_request_duration_seconds_count", route)
        seconds = total("machineguard_http_request_duration_seconds_sum", route)
        routes.append(RouteMetrics(
            route=route, requests=int(total("machineguard_http_requests_total", route)),
            rejected=int(total("machineguard_http_requests_total", route, "4")),
            errors=int(total("machineguard_http_requests_total", route, "5")),
            mean_ms=seconds / count * 1000 if count else None,
        ))
    return routes


def _stage_status(stage: str, purpose: str, url: str | None) -> ServiceStatus:
    if not url:
        return ServiceStatus(stage, purpose, "Not configured", "gray", "Available with Docker Compose")
    try:
        response = httpx.get(f"{url.rstrip('/')}/health", timeout=STAGE_TIMEOUT_SECONDS)
    except httpx.ConnectError:
        return ServiceStatus(stage, purpose, "Not running", "gray", "No active release at this stage")
    except (httpx.HTTPError, httpx.InvalidURL):
        return ServiceStatus(stage, purpose, "No response", "orange", "The health check did not complete")
    try:
        body = response.json()
    except ValueError:
        body = None
    if response.status_code != 200 or not isinstance(body, dict):
        return ServiceStatus(stage, purpose, "Unhealthy", "red", f"HTTP {response.status_code}")
    if "challenger_enabled" in body:
        if body.get("disabled_reason"):
            return ServiceStatus(stage, purpose, "Fallback", "orange", "All traffic returned to the champion")
        return ServiceStatus(stage, purpose, "Ready", "green", f"{body.get('configured_percentage')}% of traffic to the candidate")
    run_id = body.get("model_run_id")
    return ServiceStatus(stage, purpose, "Ready", "green", f"Registry version {body.get('model_version')}",
                         run_id if isinstance(run_id, str) else None)


def service_status(health: HealthResponse) -> list[ServiceStatus]:
    """Check the optional stages in parallel, so one slow stage does not add to the others."""
    benchmark = ServiceStatus(
        "Benchmark API", "Dashboard predictions", "Ready", "green",
        f"Registry version {health.model_version}" if health.model_version else "Verified benchmark run", health.model_run_id,
    )
    with ThreadPoolExecutor(len(STAGES)) as pool:
        optional = pool.map(lambda item: _stage_status(item[0], item[1], os.getenv(item[2])), STAGES)
        return [benchmark, *optional]
