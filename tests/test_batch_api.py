"""Check batch analysis, the source of stored predictions, and the simulator against a running application."""

from threading import Event

import httpx
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from src import simulator
from src.access_keys import KEY_HEADER, create_key
from src.api import app as serving
from src.api.analysis import analyze_batch
from src.api.security import BATCH_COST, MAX_BATCH_BYTES, RateLimiter
from src.api.schemas import GUEST_BATCH_ROWS
from src.anomaly.artifacts import ReferenceDetector
from src.anomaly.isolation_forest import fit_isolation_forest
from src.features.preprocessing import DataPartition
from src.models.artifacts import ModelArtifact
from src.models.boosting import build_xgboost
from src.models.logistic import build_logistic_baseline
from tests.test_analysis_api import splits  # noqa: F401
from tests.test_inference_api import EXAMPLE, configured_model, tracked_model  # noqa: F401


OBSERVATIONS = [
    {**EXAMPLE, "machine_type": "LMH"[index % 3], "torque_nm": 20.0 + index, "tool_wear_min": 4 * index} for index in range(60)
]


@pytest.fixture
def client(configured_model, splits, monkeypatch):  # noqa: F811
    detector = ReferenceDetector(fit_isolation_forest(splits.train), "detector-run", "1")
    monkeypatch.setattr(serving, "load_reference_detector", lambda _client: detector)
    with TestClient(serving.create_app()) as test_client:
        yield test_client


def test_batch_equals_single_requests_and_is_stored_only_on_request(client):
    singles = [client.post("/analyze", json=item).json() for item in OBSERVATIONS]
    stored = client.get("/predictions").json()["total"]
    batch = client.post("/analyze/batch", json={"observations": OBSERVATIONS}).json()
    assert [(item["failure_probability"], item["alert"], item["anomaly_score"], item["is_anomaly"], item["leading"])
            for item in batch["items"]] == [
        (single["prediction"]["failure_probability"], single["prediction"]["alert"], single["anomaly"]["anomaly_score"],
         single["anomaly"]["is_anomaly"], single["explanation"]["contributions"][0]) for single in singles]
    assert batch["saved"] is False and {item["prediction_id"] for item in batch["items"]} == {None}
    assert client.get("/predictions").json()["total"] == stored

    named = [{**item, "machine_id": "Press-01"} for item in OBSERVATIONS[:3]]
    saved = client.post("/analyze/batch", json={"observations": named, "save": True}).json()
    history = client.get("/predictions", params={"source": "csv", "machine_id": "Press-01"}).json()
    assert {item["prediction_id"] for item in history["items"]} == {item["prediction_id"] for item in saved["items"]}
    assert history["total"] == 3 and {item["source"] for item in history["items"]} == {"csv"}
    detail = client.get(f"/predictions/{saved['items'][0]['prediction_id']}").json()
    assert detail["explanation"]["contributions"][0] == saved["items"][0]["leading"]


@pytest.mark.parametrize("build", [build_xgboost, build_logistic_baseline])
def test_batch_explains_each_supported_model(splits, build):  # noqa: F811
    train: DataPartition = splits.train
    artifact = ModelArtifact(build().fit(train.X, train.y), 0.5)
    payloads = [serving.PredictionRequest(**item) for item in OBSERVATIONS]
    batch = analyze_batch(artifact, None, payloads)
    for payload, row in zip(payloads, batch, strict=True):
        (probability, anomaly, leading), = analyze_batch(artifact, None, [payload])
        assert row[0] == pytest.approx(probability, abs=1e-12) and anomaly is None
        assert row[2].feature == leading.feature and row[2].contribution == pytest.approx(leading.contribution, abs=1e-9)


def test_invalid_batches_and_labels_are_rejected(client):
    for body in ({"observations": []}, {"observations": [EXAMPLE] * 501}, {"observations": [{**EXAMPLE, "torque_nm": -1}]},
                 {"observations": [{**EXAMPLE, "machine_id": "=1+1"}]}):
        assert client.post("/analyze/batch", json=body).status_code == 422
    for params in ({"source": "sensor"}, {"machine_id": "@x"}):
        assert client.post("/analyze", params=params, json=EXAMPLE).status_code == 422
    assert client.get("/predictions").json()["total"] == 0

    # The largest valid batch fits the limit of its route. Other routes keep the small limit.
    widest = {"machine_type": "M", "air_temperature_k": 298.12345678901234, "process_temperature_k": 308.12345678901234,
              "rotational_speed_rpm": 1551, "torque_nm": 42.123456789012345, "tool_wear_min": 100, "machine_id": "x" * 40}
    assert client.post("/analyze/batch", json={"observations": [widest] * 500}).status_code == 200
    assert client.post("/analyze/batch", content=b" " * (MAX_BATCH_BYTES + 1)).status_code == 413
    assert client.post("/analyze", content=b" " * 20_000).status_code == 413


def test_batch_uses_more_of_the_request_limit():
    limiter = RateLimiter(60, clock=lambda: 0.0)
    assert [limiter.wait("a", None, BATCH_COST) for _ in range(6)] == [0.0] * 6
    assert limiter.wait("a", None, BATCH_COST) == BATCH_COST
    # A limit below the cost still allows one batch per minute.
    assert limiter.wait("b", 5, BATCH_COST) == 0.0 and limiter.wait("b", 5) > 0


def test_simulator_reports_each_machine_without_outcomes(client):
    machines = simulator.create_machines("mixed", 4, 42)
    assert [item.name for item in machines] == ["Normal-01", "Tool-wear-01", "Overheating-01", "Normal-02"]
    simulator.run(client, machines, 0, Event(), rounds=3)
    client.post("/analyze", params={"source": "manual", "machine_id": "Press-01"}, json=EXAMPLE)
    status = client.get("/machines").json()
    assert [item["machine_id"] for item in status] == ["Normal-01", "Normal-02", "Overheating-01", "Tool-wear-01"]
    for item in status:
        assert len(item["trend"]) == 3 and item["latest"]["source"] == "simulator" and item["latest"]["actual_failure"] is None
        assert item["trend"][-1]["predicted_at"] == item["latest"]["predicted_at"] > item["trend"][0]["predicted_at"]


def test_simulated_readings_are_valid_and_repeatable():
    first, second = (simulator.create_machines("mixed", simulator.MAX_MACHINES, 7) for _ in range(2))
    for machine, copy in zip(first, second, strict=True):
        for step in range(2 * simulator.CYCLE):
            machine.step = copy.step = step
            readings = machine.readings()
            assert readings == copy.readings() and serving.PredictionRequest(**readings)


def test_simulator_keeps_its_place_and_reports_a_problem_once(caplog):
    answers = iter([503, 503, 200, 200])
    api = httpx.Client(base_url="http://test", transport=httpx.MockTransport(lambda _: httpx.Response(next(answers))))
    machine, = simulator.create_machines("normal", 1, 42)
    with caplog.at_level("INFO"), api:
        simulator.run(api, [machine], 0, Event(), rounds=4)
    assert machine.step == 2
    assert [item.message for item in caplog.records if item.name == "machineguard.simulator"] == [
        "The API returned HTTP 503. The simulator tries again every 0 seconds.", "The API accepts readings again."]


def test_a_guest_key_analyzes_but_never_stores(configured_model, tmp_path, monkeypatch):  # noqa: F811
    keys = tmp_path / "keys.json"
    guest, operator = ({KEY_HEADER: create_key(keys, role, role)} for role in ("guest", "operator"))
    monkeypatch.setenv("MACHINEGUARD_API_KEYS_FILE", str(keys))
    with TestClient(serving.create_app()) as api:
        def post(path, body, headers=guest, **params):
            return api.post(path, json=body, headers=headers, params=params)

        single = post("/analyze", EXAMPLE, save=False)
        assert single.status_code == 200 and "prediction_id" not in single.json()["prediction"]
        stored = post("/analyze", EXAMPLE, operator).json()["prediction"]
        assert single.json()["prediction"]["failure_probability"] == stored["failure_probability"]
        assert post("/analyze/batch", {"observations": [EXAMPLE] * GUEST_BATCH_ROWS}).status_code == 200
        assert post("/analyze/batch", {"observations": [EXAMPLE] * (GUEST_BATCH_ROWS + 1)}).status_code == 413
        assert post("/analyze/batch", {"observations": [EXAMPLE], "save": True}).status_code == 403
        feedback = {"actual_failure": 1, "feedback_source": "demo"}
        for path, body in (("/analyze", EXAMPLE), ("/predict", EXAMPLE), ("/explain", EXAMPLE),
                           (f"/predictions/{stored['prediction_id']}/feedback", feedback)):
            assert post(path, body).status_code == 403
        history = api.get("/predictions", headers=guest).json()
        assert history["total"] == 1 and history["items"][0]["actual_failure"] is None
