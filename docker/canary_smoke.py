"""Exercise canary routing, fallback and actual Prometheus scrapes in an isolated demo."""

import hashlib
import json
import math
import sys
from collections import Counter
from time import monotonic, sleep

import httpx

from src.access_keys import client_headers


BASE = "http://127.0.0.1:8002"
PROBE = {"machine_type": "L", "air_temperature_k": 300.0, "process_temperature_k": 310.0,
         "rotational_speed_rpm": 1500, "torque_nm": 40.0, "tool_wear_min": 100}


def assignment(request_id: str) -> str:
    bucket = int.from_bytes(hashlib.sha256(request_id.encode()).digest()[:8], "big") % 100
    return "challenger" if bucket < 10 else "champion"


def scrape(expected: dict[str, float]) -> None:
    deadline = monotonic() + 45
    with httpx.Client(base_url="http://prometheus:9090", timeout=5, trust_env=False) as prom:
        while monotonic() < deadline:
            values = {}
            for query in expected:
                result = prom.get("/api/v1/query", params={"query": query}).raise_for_status().json()["data"]["result"]
                values[query] = float(result[0]["value"][1]) if len(result) == 1 else -1
            if values == expected:
                return
            sleep(1)
    raise AssertionError(f"Prometheus canary metrics did not match: {values}")


def analyze(client: httpx.Client, request_id: str, served: str) -> dict:
    """Check that the explanation reproduces the score of the model that served this request."""
    result = client.post("/analyze", json=PROBE, headers={"X-Request-ID": request_id}).raise_for_status().json()
    prediction, explanation = result["prediction"], result["explanation"]
    identity = client.get("/health").raise_for_status().json()[served]
    assert prediction["served_route"] == served and prediction["canary_event_id"]
    assert all(prediction[key] == identity[key] for key in ("model_run_id", "model_version"))
    total = explanation["base_margin"] + sum(item["contribution"] for item in explanation["contributions"])
    assert math.isclose(total, explanation["raw_margin"], abs_tol=2e-5)
    assert math.isclose(1 / (1 + math.exp(-explanation["raw_margin"])), prediction["failure_probability"], abs_tol=1e-6)
    assert result["anomaly"]["detector_model"] == "machineguard-ai4i-anomaly"
    return result


def main(mode: str) -> None:
    with httpx.Client(base_url=BASE, headers=client_headers(), timeout=20, trust_env=False) as client:
        if mode == "traffic":
            health = client.get("/health").raise_for_status().json()
            assert health["configured_percentage"] == 10 and health["challenger_enabled"]
            counts, alerts = Counter(), Counter()
            for i in range(100):
                request_id = f"canary-smoke-{i:03d}"
                route = assignment(request_id)
                result = client.post("/predict", json=PROBE, headers={"X-Request-ID": request_id}).raise_for_status().json()
                assert result["request_id"] == request_id and result["assigned_route"] == result["served_route"] == route
                assert result["alert"] == (result["failure_probability"] >= result["decision_threshold"])
                identity = health[route]
                assert result["model_run_id"] == identity["model_run_id"] and result["model_version"] == identity["model_version"]
                if route == "challenger":
                    assert result["approval_run_id"] == identity["approval_run_id"] and result["deployment_id"] == identity["deployment_id"]
                counts[route] += 1
                alerts[route] += int(result["alert"])
            assert counts["champion"] > 0 and counts["challenger"] > 0
            expected = {'up{job="machineguard-canary"}': 1, 'machineguard_canary_challenger_enabled{job="machineguard-canary"}': 1}
            for route in ("champion", "challenger"):
                for metric, value in (("assignments_total", counts[route]), ("predictions_total", counts[route]), ("alerts_total", alerts[route])):
                    expected[f'machineguard_canary_{metric}{{job="machineguard-canary",route="{route}"}}'] = value
                expected[f'machineguard_canary_backend_duration_seconds_count{{job="machineguard-canary",backend="{route}",operation="predict",outcome="success"}}'] = counts[route]
                expected[f'machineguard_canary_backend_calls_total{{job="machineguard-canary",backend="{route}",operation="predict",outcome="error"}}'] = 0
            scrape(expected)
            print(json.dumps({"assignments": dict(counts), "alerts": dict(alerts), "prometheus_canary": "passed"}))
            return
        if mode == "analysis":
            results = {}
            for route in ("champion", "challenger"):
                request_id = next(f"canary-analysis-{i}" for i in range(1000) if assignment(f"canary-analysis-{i}") == route)
                results[route] = analyze(client, request_id, route)
            assert results["champion"]["explanation"] != results["challenger"]["explanation"]
            assert results["champion"]["anomaly"] == results["challenger"]["anomaly"]
            print(json.dumps({"canary_mode": mode, "routes": sorted(results)}))
            return
        request_id = next(f"canary-check-{i}" for i in range(1000) if assignment(f"canary-check-{i}") == "challenger")
        result = client.post("/predict", json=PROBE, headers={"X-Request-ID": request_id}).raise_for_status().json()
        if mode == "champion-only":
            assert result["assigned_route"] == result["served_route"] == "champion"
            assert result.get("fallback_reason") is None
            health = client.get("/health").raise_for_status().json()
            assert health["configured_percentage"] == 0 and not health["challenger_enabled"]
            scrape({'machineguard_canary_challenger_enabled{job="machineguard-canary"}': 0})
            print(json.dumps({"canary_mode": mode, "served_route": result["served_route"]}))
            return
        assert result["assigned_route"] == "challenger"
        if mode == "final":
            health = client.get("/health").raise_for_status().json()
            assert health["configured_percentage"] == 100 and health["challenger_enabled"]
            assert result["served_route"] == "challenger" and result["promotion_id"] == health["promotion_id"]
            for index in range(6):
                prediction = client.post("/predict", json=PROBE, headers={"X-Request-ID": f"final-{index}"}).raise_for_status().json()
                assert prediction["assigned_route"] == prediction["served_route"] == "challenger"
                assert prediction["promotion_id"] == health["promotion_id"]
            assert analyze(client, "final-analysis", "challenger")["prediction"]["promotion_id"] == health["promotion_id"]
            scrape({'machineguard_canary_challenger_weight_percent{job="machineguard-canary"}': 100})
        elif mode == "fallback":
            assert result["served_route"] == "champion" and result["fallback_reason"]
            assert not client.get("/health").raise_for_status().json()["challenger_enabled"]
            assert analyze(client, request_id, "champion")["prediction"]["fallback_reason"] == result["fallback_reason"]
            scrape({'machineguard_canary_challenger_enabled{job="machineguard-canary"}': 0})
        elif mode == "rearmed":
            assert result["served_route"] == "challenger"
        else:
            raise ValueError("Unknown smoke mode.")
        print(json.dumps({"canary_mode": mode, "served_route": result["served_route"], "model_run_id": result["model_run_id"]}))


if __name__ == "__main__":
    main(sys.argv[1])
