"""Send synthetic readings and verify API metrics in Prometheus."""

import json
import os
from time import monotonic, sleep

import httpx
from prometheus_client.parser import text_string_to_metric_families

from smoke import SAMPLE_READING


REQUESTS = "machineguard_http_requests_total"
DURATION = "machineguard_http_request_duration_seconds"
ALERTS = "machineguard_prediction_alerts_total"


def prediction_samples(exposition: str) -> dict[tuple[str, str], float]:
    samples = {}
    for family in text_string_to_metric_families(exposition):
        for sample in family.samples:
            if sample.name == ALERTS or sample.labels.get("route") == "/predict":
                samples[(sample.name, sample.labels.get("status", ""))] = sample.value
    return samples


def wait_for_scrape(prometheus: httpx.Client, expected: dict[tuple[str, str], float]) -> None:
    targets = {("up", ""): 1, **expected}
    selectors = {}
    for name, status in targets:
        labels = 'job="machineguard-api"'
        if status:
            labels += f',route="/predict",status="{status}"'
        selectors[(name, status)] = f"{name}{{{labels}}}"

    observed = {}
    deadline = monotonic() + 30
    while monotonic() < deadline:
        for key, selector in selectors.items():
            response = prometheus.get("/api/v1/query", params={"query": selector}).raise_for_status().json()
            series = response["data"]["result"]
            observed[key] = float(series[0]["value"][1]) if len(series) == 1 else -1.0
        if all(observed[key] >= value for key, value in targets.items()):
            return
        sleep(1)
    raise RuntimeError(f"Prometheus samples {observed} did not reach the expected values {targets}.")


def main() -> None:
    with httpx.Client(base_url=os.environ["MACHINEGUARD_API_URL"], timeout=10) as api:
        before = prediction_samples(api.get("/metrics").raise_for_status().text)
        alarm = api.post("/predict", json=SAMPLE_READING).raise_for_status().json()
        normal = api.post("/predict", json={**SAMPLE_READING, "machine_type": "L"}).raise_for_status().json()
        rejected = api.post("/predict", json={**SAMPLE_READING, "air_temperature_k": 0})
        after = prediction_samples(api.get("/metrics").raise_for_status().text)

    assert alarm["alert"] and not normal["alert"] and rejected.status_code == 422
    assert alarm["decision_threshold"] == alarm["failure_probability"] == 0.2691360414028168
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

    with httpx.Client(base_url="http://prometheus:9090", timeout=5) as prometheus:
        wait_for_scrape(prometheus, {key: after[key] for key in increments})

    print(json.dumps({"accepted": 2, "rejected": 1, "alerts": 1, "prometheus_scrape": "passed"}))


if __name__ == "__main__":
    main()
