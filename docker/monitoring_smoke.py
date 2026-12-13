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
    selectors = []
    for name, status in expected:
        labels = 'job="machineguard-api"'
        if status:
            labels += f',route="/predict",status="{status}"'
        selectors.append(f"{name}{{{labels}}}")
    query = 'up{job="machineguard-api"} or ' + " or ".join(selectors)
    deadline = monotonic() + 30
    while monotonic() < deadline:
        response = prometheus.get("/api/v1/query", params={"query": query}).raise_for_status().json()
        values = {
            (row["metric"]["__name__"], row["metric"].get("status", "")): float(row["value"][1])
            for row in response["data"]["result"]
        }
        if values.get(("up", "")) == 1 and all(values.get(key, -1) >= value for key, value in expected.items()):
            return
        sleep(1)
    raise RuntimeError(f"Prometheus did not scrape the expected prediction metrics: {expected}")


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
