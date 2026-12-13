"""Read readiness and predictions from the configured FastAPI server."""

import os

import httpx

from src.api.schemas import HealthResponse, PredictionResponse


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


def predict(client: httpx.Client, readings: dict[str, str | int | float]) -> PredictionResponse:
    try:
        response = client.post("/predict", json=readings)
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
        return PredictionResponse.model_validate(response.json(), strict=True)
    except httpx.HTTPStatusError as error:
        raise DashboardAPIError(f"The prediction API returned HTTP {response.status_code}. Try again.") from error
    except ValueError as error:
        raise DashboardAPIError("The prediction API returned an unexpected response.") from error
