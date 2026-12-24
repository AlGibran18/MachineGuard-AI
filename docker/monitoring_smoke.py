"""Send synthetic readings and verify metrics in Prometheus and optionally Grafana."""

import json
import os
from math import isfinite
from time import monotonic, sleep

import httpx
from prometheus_client.parser import text_string_to_metric_families

from smoke import BENCHMARK_THRESHOLD, SAMPLE_READING
from src.access_keys import client_headers


# This AI4I validation row defines the frozen threshold, so its score must equal it and raise an alert.
BOUNDARY_READING = {
    "machine_type": "L", "air_temperature_k": 302.0, "process_temperature_k": 310.8,
    "rotational_speed_rpm": 1615, "torque_nm": 29.0, "tool_wear_min": 235,
}
REQUESTS = "machineguard_http_requests_total"
DURATION = "machineguard_http_request_duration_seconds"
ALERTS = "machineguard_prediction_alerts_total"
SCORING_ROUTES = ("/predict", "/analyze")


def prediction_samples(exposition: str) -> dict[tuple[str, str], float]:
    """Total each metric over both routes that score and record an observation."""
    samples = {}
    for family in text_string_to_metric_families(exposition):
        for sample in family.samples:
            if sample.name == ALERTS or sample.labels.get("route") in SCORING_ROUTES:
                key = (sample.name, sample.labels.get("status", ""))
                samples[key] = samples.get(key, 0) + sample.value
    return samples


def query_vector(client: httpx.Client, path: str, expression: str) -> list[dict]:
    response = client.get(path, params={"query": expression}).raise_for_status().json()
    assert response["status"] == "success" and response["data"]["resultType"] == "vector", response
    return response["data"]["result"]


def wait_for_scrape(prometheus: httpx.Client, expected: dict[tuple[str, str], float]) -> None:
    targets = {("up", ""): 1, **expected}
    selectors = {}
    for name, status in targets:
        labels = 'job="machineguard-api"'
        if status:
            labels += f',route=~"{'|'.join(SCORING_ROUTES)}",status="{status}"'
        selectors[(name, status)] = f"sum({name}{{{labels}}})"

    observed = {}
    deadline = monotonic() + 30
    while monotonic() < deadline:
        for key, selector in selectors.items():
            series = query_vector(prometheus, "/api/v1/query", selector)
            observed[key] = float(series[0]["value"][1]) if len(series) == 1 else -1.0
        if all(observed[key] >= value for key, value in targets.items()):
            return
        sleep(1)
    raise RuntimeError(f"Prometheus samples {observed} did not reach the expected values {targets}.")


def grafana_dashboard(grafana: httpx.Client) -> dict:
    deadline = monotonic() + 30
    while monotonic() < deadline:
        response = grafana.get("/api/dashboards/uid/machineguard-api")
        if response.status_code != 404:
            return response.raise_for_status().json()["dashboard"]
        sleep(1)
    raise RuntimeError("Grafana did not provision the MachineGuard API dashboard.")


def verify_grafana(
    grafana: httpx.Client, after: dict[tuple[str, str], float], *, latency_expected: bool
) -> None:
    dashboard = grafana_dashboard(grafana)
    assert dashboard["title"] == "MachineGuard API" and not dashboard["editable"]

    results = {}
    for panel in dashboard["panels"]:
        uid = panel["datasource"]["uid"]
        assert uid == "machineguard-prometheus"
        series = query_vector(
            grafana, f"/api/datasources/proxy/uid/{uid}/api/v1/query", panel["targets"][0]["expr"]
        )
        results[panel["title"]] = {
            sample["metric"].get("status", ""): float(sample["value"][1]) for sample in series
        }

    assert results["API scrape status"] == {"": 1}, results
    assert results["Rejected predictions"] == {"": after[(REQUESTS, "422")]}, results
    assert results["Server errors"] == {"": 0}, results
    assert results["Model failure alerts"] == {"": after[(ALERTS, "")]}, results
    requests = results["Prediction requests by HTTP status"]
    for status in ("200", "422"):
        assert requests.get(status) == after[(REQUESTS, status)], results
    if latency_expected:
        latency = results["Prediction latency p95"][""]
        assert isfinite(latency) and latency > 0, results


def main() -> None:
    grafana_url = os.environ.get("MACHINEGUARD_GRAFANA_URL")
    with (
        httpx.Client(base_url=os.environ["MACHINEGUARD_API_URL"], headers=client_headers(), timeout=10) as api,
        httpx.Client(base_url="http://prometheus:9090", timeout=5) as prometheus,
    ):
        before = prediction_samples(api.get("/metrics").raise_for_status().text)
        latency_count = (f"{DURATION}_count", "200")
        latency_expected = bool(grafana_url) and before.get(latency_count, 0) > 0
        if latency_expected:
            wait_for_scrape(prometheus, {latency_count: before[latency_count]})

        alarm = api.post("/predict", json=BOUNDARY_READING).raise_for_status().json()
        normal = api.post("/analyze", json={**BOUNDARY_READING, "tool_wear_min": 0}).raise_for_status().json()["prediction"]
        rejected = api.post("/predict", json={**SAMPLE_READING, "air_temperature_k": 0})
        after = prediction_samples(api.get("/metrics").raise_for_status().text)

        verify_demo(alarm, normal, rejected.status_code, before, after, prometheus)

    result = {"accepted": 2, "rejected": 1, "alerts": 1, "prometheus_scrape": "passed"}
    if grafana_url:
        with httpx.Client(base_url=grafana_url, timeout=5) as grafana:
            verify_grafana(grafana, after, latency_expected=latency_expected)
        result["grafana_dashboard"] = "passed"
    print(json.dumps(result))


def verify_demo(
    alarm: dict,
    normal: dict,
    rejected_status: int,
    before: dict[tuple[str, str], float],
    after: dict[tuple[str, str], float],
    prometheus: httpx.Client,
) -> None:
    assert alarm["alert"] and not normal["alert"] and rejected_status == 422
    assert alarm["decision_threshold"] == alarm["failure_probability"] == BENCHMARK_THRESHOLD
    assert normal["model_run_id"] == alarm["model_run_id"]

    increments = {
        (REQUESTS, "200"): 2,
        (REQUESTS, "422"): 1,
        (f"{DURATION}_count", "200"): 2,
        (f"{DURATION}_count", "422"): 1,
        (ALERTS, ""): 1,
    }
    for key, increment in increments.items():
        assert after[key] - before.get(key, 0) == increment, key
    for status in ("200", "422"):
        key = (f"{DURATION}_sum", status)
        assert after[key] > before.get(key, 0), key

    wait_for_scrape(prometheus, {key: after[key] for key in increments})


if __name__ == "__main__":
    main()
