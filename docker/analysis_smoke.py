"""Check the anomaly, explanation, and combined analysis routes of the running API."""

import json
import math
import os

import httpx

from smoke import SAMPLE_READING
from src.access_keys import client_headers


BENCHMARK_ANOMALY_THRESHOLD = 0.6250994933966336


def main() -> None:
    with httpx.Client(base_url=os.environ["MACHINEGUARD_API_URL"], headers=client_headers(), timeout=10.0) as client:
        def post(route: str) -> dict:
            return client.post(route, json=SAMPLE_READING).raise_for_status().json()

        anomaly, explained, analysis = post("/detect-anomaly"), post("/explain"), post("/analyze")
        for route in ("/detect-anomaly", "/explain", "/analyze"):
            assert client.post(route, json={**SAMPLE_READING, "torque_nm": -1}).status_code == 422
        batch = client.post("/analyze/batch", json={"observations": [SAMPLE_READING] * 3}).raise_for_status().json()
        history = client.get("/predictions", params={"limit": 1}).raise_for_status().json()

    assert math.isclose(anomaly["anomaly_threshold"], BENCHMARK_ANOMALY_THRESHOLD, rel_tol=1e-9)
    assert anomaly["is_anomaly"] == (anomaly["anomaly_score"] >= anomaly["anomaly_threshold"])
    explanation = explained.pop("explanation")
    contributions = sum(item["contribution"] for item in explanation["contributions"])
    assert math.isclose(explanation["base_margin"] + contributions, explanation["raw_margin"], abs_tol=2e-5)
    score = 1 / (1 + math.exp(-explanation["raw_margin"]))
    assert math.isclose(score, explained["failure_probability"], abs_tol=1e-6)

    prediction = analysis["prediction"]
    assert {key: prediction.get(key) for key in explained} == explained
    assert analysis["explanation"] == explanation and analysis["anomaly"] == anomaly
    assert history["items"][0]["prediction_id"] == prediction["prediction_id"]
    # A batch returns the same values and stays out of the history by default.
    assert batch["saved"] is False and batch["items"] == [{
        "failure_probability": prediction["failure_probability"], "alert": prediction["alert"],
        "anomaly_score": anomaly["anomaly_score"], "is_anomaly": anomaly["is_anomaly"],
        "leading": explanation["contributions"][0], "prediction_id": None,
    }] * 3
    print(json.dumps({"prediction": explained, "explanation": explanation, "anomaly": anomaly}, sort_keys=True))


if __name__ == "__main__":
    main()
