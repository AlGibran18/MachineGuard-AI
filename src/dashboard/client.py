"""Read readiness, analyses, and prediction history from the configured FastAPI server."""

import os

import httpx

from src.api.schemas import (
    AnalysisResponse, FeedbackRequest, HealthResponse, PredictionHistory, PredictionRecord, QualityReport,
)


FIELD_LABELS = {
    "machine_type": "Product type",
    "air_temperature_k": "Air temperature",
    "process_temperature_k": "Process temperature",
    "rotational_speed_rpm": "Rotational speed",
    "torque_nm": "Torque",
    "tool_wear_min": "Tool wear",
}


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
