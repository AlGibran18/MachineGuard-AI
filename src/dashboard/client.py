"""Read analyses, prediction history, and deployment state from the configured MachineGuard services."""

import math
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import time

import httpx
from prometheus_client.parser import text_string_to_metric_families
from pydantic import TypeAdapter

from src.access_keys import GUEST_KEY_FILE, client_headers
from src.api.schemas import (
    AnalysisResponse, BatchObservation, BatchRequest, BatchResponse, DeploymentResponse, DriftReport, FeedbackRequest,
    HealthResponse, MachineStatus, PredictionDetail, PredictionHistory, PredictionRecord, QualityReport, SourcePromotion, VersionDetail,
)
from src.api.security import BATCH_COST, BATCH_PATH, OPEN_PATHS
from src.dashboard import access


FIELD_LABELS = {
    "machine_type": "Product type",
    "air_temperature_k": "Air temperature",
    "process_temperature_k": "Process temperature",
    "rotational_speed_rpm": "Rotational speed",
    "torque_nm": "Torque",
    "tool_wear_min": "Tool wear",
}
# Quantities that the model calculates from the readings above.
CALCULATED_LABELS = {
    "mechanical_power_w": "Mechanical power",
    "temperature_difference_k": "Temperature difference",
    "torque_wear_load_min_nm": "Torque-wear load",
}

UNITS = {
    "air_temperature_k": "K", "process_temperature_k": "K", "rotational_speed_rpm": "rpm",
    "torque_nm": "Nm", "tool_wear_min": "min",
    "mechanical_power_w": "W", "temperature_difference_k": "K", "torque_wear_load_min_nm": "min Nm",
}
MODEL_ROUTES = ("/analyze", "/predict", "/explain", "/detect-anomaly")
# Optional services on the Compose network. They run only with their own Compose profile.
STAGES = (
    ("Staging", "Approved candidate", "MACHINEGUARD_STAGING_URL"),
    ("Canary gateway", "Gradual traffic", "MACHINEGUARD_CANARY_URL"),
    ("Production", "Final promoted model", "MACHINEGUARD_PRODUCTION_URL"),
)
STAGE_TIMEOUT_SECONDS = 4.0
BATCH_TIMEOUT_SECONDS = 30.0
IDENTITY_LABELS = {
    "registry_model": "Registry model", "model_version": "Registry version", "model_run_id": "Model run ID",
    "model_source": "Feedback source", "approval_run_id": "Approval run ID", "deployment_id": "Deployment ID",
    "promotion_id": "Promotion ID", "rollout_id": "Rollout ID",
}
ROUTE_FILTER = 'job="machineguard-api",route=~"' + "|".join(MODEL_ROUTES) + '"'


@dataclass(frozen=True)
class RouteMetrics:
    route: str
    requests: int
    rejected: int
    errors: int
    mean_ms: float | None
    p95_ms: float | None


@dataclass(frozen=True)
class ServiceStatus:
    stage: str
    purpose: str
    status: str
    color: str
    detail: str
    model_run_id: str | None = None
    identity: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TrafficHistory:
    """Prometheus samples from the last hour. The message explains why no samples are available."""

    message: str | None = None
    requests: list[dict] = field(default_factory=list)
    latency: list[dict] = field(default_factory=list)
    firing: list[str] = field(default_factory=list)
    start: datetime | None = None
    end: datetime | None = None


class DashboardAPIError(Exception):
    """A user-facing error from the dashboard's API connection."""


def _limit_visitor(visitor: str) -> Callable[[httpx.Request], None]:
    """Give every visitor an own allowance, because all guests share one API key."""
    limiter = access.visitor_limiter()

    def check(request: httpx.Request) -> None:
        path = request.url.path
        if path not in OPEN_PATHS and limiter.wait(visitor, BATCH_COST if path == BATCH_PATH else 1):
            raise DashboardAPIError("You have sent many requests. Wait a minute, then try again.")

    return check


def create_client() -> httpx.Client:
    """Connect with the key of the dashboard, or with the guest key for a public visitor."""
    try:
        url = httpx.URL(os.getenv("MACHINEGUARD_API_URL", "http://127.0.0.1:8000"))
    except httpx.InvalidURL as error:
        raise DashboardAPIError("Set MACHINEGUARD_API_URL to a valid HTTP or HTTPS URL.") from error
    if url.scheme not in ("http", "https") or not url.host:
        raise DashboardAPIError("Set MACHINEGUARD_API_URL to a valid HTTP or HTTPS URL.")
    try:
        guest = not access.can_write()
        headers = client_headers(GUEST_KEY_FILE) if guest else client_headers()
        if guest and not headers:
            raise ValueError("A public dashboard needs a guest key.")
    except (OSError, ValueError) as error:
        raise DashboardAPIError("The API key of the dashboard could not be read. Check the key file on the server.") from error
    hooks = {"request": [_limit_visitor(access.visitor_address())]} if guest else {}
    return httpx.Client(base_url=url, timeout=5.0, headers=headers, event_hooks=hooks)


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


def _check_access(response: httpx.Response) -> None:
    """Explain a request that the API stopped before it reached the model."""
    if response.status_code == 429:
        raise DashboardAPIError("The API received too many requests. Wait a moment, then try again.")
    if response.status_code in (401, 403):
        raise DashboardAPIError("The API rejected the key of the dashboard. Check its key and role on the server.")


def check_health(client: httpx.Client) -> HealthResponse:
    try:
        response = client.get("/health")
        response.raise_for_status()
        return HealthResponse.model_validate(response.json(), strict=True)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
        raise DashboardAPIError("The prediction API is unavailable. Check that FastAPI is running, then refresh.") from error


def analyze(client: httpx.Client, readings: dict[str, str | int | float], save: bool = True) -> AnalysisResponse:
    """Request the prediction, its explanation, and the anomaly result in one call."""
    try:
        response = client.post("/analyze", params={"source": "manual", "save": save}, json=readings)
    except httpx.TimeoutException as error:
        raise DashboardAPIError("The prediction request timed out. Try again.") from error
    except (httpx.RequestError, httpx.InvalidURL) as error:
        raise DashboardAPIError("Cannot reach the prediction API. Check that FastAPI is running, then try again.") from error

    _check_access(response)
    if response.status_code == 422:
        fields = _rejected_fields(response)
        message = f"Check the readings for {fields}." if fields else "Check the six input readings."
        raise DashboardAPIError(f"The API rejected the readings. {message}")
    try:
        response.raise_for_status()
        result = AnalysisResponse.model_validate(response.json(), strict=True)
        if result.explanation:
            explained = {item.feature: item.value for item in result.explanation.contributions
                         if item.feature not in CALCULATED_LABELS}
            if explained != readings:
                raise ValueError("The explanation describes different readings.")
        return result
    except httpx.HTTPStatusError as error:
        raise DashboardAPIError(f"The prediction API returned HTTP {response.status_code}. Try again.") from error
    except ValueError as error:
        raise DashboardAPIError("The prediction API returned an unexpected response.") from error


def analyze_batch(client: httpx.Client, observations: list[BatchObservation], save: bool) -> BatchResponse:
    """Analyze validated observations and require one result for each of them."""
    try:
        response = client.post(
            "/analyze/batch", json=BatchRequest(observations=observations, save=save).model_dump(), timeout=BATCH_TIMEOUT_SECONDS,
        )
        _check_access(response)
        if response.status_code in (413, 422):
            raise DashboardAPIError("The API rejected the file. Check its values and size, then try again.")
        result = BatchResponse.model_validate_json(response.raise_for_status().content, strict=True)
        if len(result.items) != len(observations):
            raise ValueError("The API did not answer every row.")
        return result
    except httpx.TimeoutException as error:
        raise DashboardAPIError("The batch request timed out. Try a smaller file.") from error
    except (httpx.HTTPError, ValueError) as error:
        raise DashboardAPIError("The batch analysis is unavailable. Try again.") from error


def _read[Result](client: httpx.Client, path: str, schema: type[Result], message: str, params: dict | None = None) -> Result:
    """Read one resource. An unavailable resource keeps the reason given by the API."""
    try:
        response = client.get(path, params=params)
        _check_access(response)
        if response.status_code == 503:
            detail = response.json().get("detail")
            raise DashboardAPIError(detail if isinstance(detail, str) else message)
        # JSON mode keeps strict checks while accepting the response types that JSON can represent.
        return TypeAdapter(schema).validate_json(response.raise_for_status().content, strict=True)
    except (httpx.HTTPError, ValueError, AttributeError) as error:
        raise DashboardAPIError(message) from error


def prediction_history(client: httpx.Client, limit: int, offset: int, filters: dict | None = None) -> PredictionHistory:
    params = {"limit": limit, "offset": offset, **{name: value for name, value in (filters or {}).items() if value is not None}}
    return _read(client, "/predictions", PredictionHistory, "Prediction history is unavailable. Refresh and try again.", params)


def prediction_detail(client: httpx.Client, prediction_id: str) -> PredictionDetail:
    return _read(client, f"/predictions/{prediction_id}", PredictionDetail, "The prediction details are unavailable.")


def quality_report(client: httpx.Client) -> QualityReport:
    return _read(client, "/feedback/quality", QualityReport, "Feedback quality results are unavailable. Refresh and try again.")


def deployment(client: httpx.Client) -> DeploymentResponse:
    return _read(client, "/deployment", DeploymentResponse, "Deployment details are unavailable. Refresh and try again.")


def machine_status(client: httpx.Client) -> list[MachineStatus]:
    return _read(client, "/machines", list[MachineStatus], "The live machine readings are unavailable. Refresh and try again.")


def drift_report(client: httpx.Client) -> DriftReport:
    return _read(client, "/drift", DriftReport, "The drift report is unavailable. Refresh and try again.")


def version_detail(client: httpx.Client, version: str) -> VersionDetail:
    return _read(client, f"/registry/versions/{version}", VersionDetail, "The version details are unavailable.")


def promotions(client: httpx.Client) -> list[SourcePromotion]:
    return _read(client, "/promotions", list[SourcePromotion], "The promotion state is unavailable. Refresh and try again.")


def submit_feedback(client: httpx.Client, prediction_id: str, feedback: FeedbackRequest) -> PredictionRecord:
    try:
        response = client.post(f"/predictions/{prediction_id}/feedback", json=feedback.model_dump())
        _check_access(response)
        if response.status_code == 409:
            raise DashboardAPIError("A different outcome is already recorded for this prediction. Refresh the history.")
        if response.status_code == 404:
            raise DashboardAPIError("This prediction was not found. Refresh the history.")
        response.raise_for_status()
        return PredictionRecord.model_validate(response.json(), strict=True)
    except (httpx.HTTPError, ValueError) as error:
        raise DashboardAPIError("Could not save the feedback. Try again.") from error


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

    def percentile(route: str, quantile: float = 0.95) -> float | None:
        """Interpolate inside histogram buckets in the same way as the Prometheus histogram_quantile function."""
        name, limits = "machineguard_http_request_duration_seconds_bucket", {}
        for sample in samples:
            if sample.name == name and sample.labels.get("route") == route:
                limit = float(sample.labels["le"])
                limits[limit] = limits.get(limit, 0) + sample.value
        if not limits or not limits.get(math.inf):
            return None
        rank, lower, below = limits[math.inf] * quantile, 0.0, 0.0
        for limit, count in sorted(limits.items()):
            if count >= rank:
                return lower if math.isinf(limit) else lower + (limit - lower) * (rank - below) / (count - below)
            lower, below = limit, count
        return None

    routes = []
    for route in MODEL_ROUTES:
        p95 = percentile(route)
        count = total("machineguard_http_request_duration_seconds_count", route)
        seconds = total("machineguard_http_request_duration_seconds_sum", route)
        routes.append(RouteMetrics(
            route=route, requests=int(total("machineguard_http_requests_total", route)),
            rejected=int(total("machineguard_http_requests_total", route, "4")),
            errors=int(total("machineguard_http_requests_total", route, "5")),
            mean_ms=seconds / count * 1000 if count else None, p95_ms=None if p95 is None else p95 * 1000,
        ))
    return routes


def _identity(body: dict) -> dict[str, str]:
    """Collect the identifiers of the serving model. The gateway reports them under its challenger."""
    values = {**(body["challenger"] if isinstance(body.get("challenger"), dict) else {}), **body}
    return {label: str(values[key]) for key, label in IDENTITY_LABELS.items() if values.get(key) is not None}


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
            reason = str(body["disabled_reason"]).replace("_", " ")
            return ServiceStatus(stage, purpose, "Fallback", "orange", f"All traffic uses the champion ({reason})",
                                 identity=_identity(body))
        return ServiceStatus(stage, purpose, "Ready", "green", f"{body.get('configured_percentage')}% of traffic to the candidate",
                             identity=_identity(body))
    run_id = body.get("model_run_id")
    return ServiceStatus(stage, purpose, "Ready", "green", f"Registry version {body.get('model_version')}",
                         run_id if isinstance(run_id, str) else None, _identity(body))


def service_status(health: HealthResponse) -> list[ServiceStatus]:
    """Check the optional stages in parallel, so one slow stage does not add to the others."""
    benchmark = ServiceStatus(
        "Benchmark API", "Dashboard predictions", "Ready", "green",
        f"Registry version {health.model_version}" if health.model_version else "Verified benchmark run", health.model_run_id,
    )
    with ThreadPoolExecutor(len(STAGES)) as pool:
        optional = pool.map(lambda item: _stage_status(item[0], item[1], os.getenv(item[2])), STAGES)
        return [benchmark, *optional]


def traffic_history() -> TrafficHistory:
    """Read request counts, latency, and firing alerts of the last hour from Prometheus."""
    url = os.getenv("MACHINEGUARD_PROMETHEUS_URL")
    if not url:
        return TrafficHistory("Prometheus is not configured. Docker Compose provides it with the monitoring profile.")
    end = int(time())
    window = {"start": end - 3600, "end": end, "step": 60}

    def query(client: httpx.Client, path: str, expression: str, **params) -> list[dict]:
        document = client.get(path, params={"query": expression, **params}).raise_for_status().json()
        return document["data"]["result"]

    def points(series: dict, name: str) -> list[dict]:
        values = ((datetime.fromtimestamp(float(moment), timezone.utc), float(value)) for moment, value in series["values"])
        return [{"Time (UTC)": moment, name: value} for moment, value in values if math.isfinite(value)]

    try:
        with httpx.Client(base_url=url, timeout=STAGE_TIMEOUT_SECONDS) as client:
            counts = query(client, "/api/v1/query_range",
                           f"sum by (status) (increase(machineguard_http_requests_total{{{ROUTE_FILTER}}}[1m]))", **window)
            latency = query(client, "/api/v1/query_range", "histogram_quantile(0.95, sum by (le) (rate("
                            f'machineguard_http_request_duration_seconds_bucket{{{ROUTE_FILTER},status="200"}}[5m])))', **window)
            firing = query(client, "/api/v1/query", 'ALERTS{alertstate="firing"}')
        return TrafficHistory(
            requests=[{**point, "Status": item["metric"]["status"]} for item in counts for point in points(item, "Requests")],
            latency=[{**point, "p95 (ms)": point["p95 (ms)"] * 1000} for item in latency for point in points(item, "p95 (ms)")],
            firing=sorted({item["metric"]["alertname"] for item in firing}),
            start=datetime.fromtimestamp(end - 3600, timezone.utc), end=datetime.fromtimestamp(end, timezone.utc),
        )
    except httpx.ConnectError:
        return TrafficHistory("Prometheus is not running. Start Docker Compose with the monitoring profile to see traffic over time.")
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError, TypeError):
        return TrafficHistory("Prometheus did not return usable data. Refresh and try again.")
