import json
import re
from pathlib import Path
from runpy import run_path
from urllib.parse import urlsplit
from urllib.request import url2pathname

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mlflow")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from mlflow import MlflowClient
from prometheus_client.parser import text_string_to_metric_families

from src.access_keys import create_key
from src.api.app import create_app
from src.api.schemas import PredictionRequest
from src.data.ai4i import BENCHMARK_SHA256
from src.model_registry import CHAMPION_ALIAS, EVIDENCE_TAG, MODEL_NAME
from src.models.artifacts import (
    ARTIFACT_PATH,
    MANIFEST_TAG,
    MODEL_FILE,
    ModelSnapshot,
    save_model_bundle,
    verify_model_bundle,
)
from src.models.boosting import build_xgboost
from src.models.deployment import ModelSelection, resolve_champion
from src.track_experiment import tracking_uri


EXAMPLE = {
    "machine_type": "M",
    "air_temperature_k": 298.4,
    "process_temperature_k": 308.8,
    "rotational_speed_rpm": 1420,
    "torque_nm": 36.0,
    "tool_wear_min": 40,
}


@pytest.fixture(scope="module")
def tracked_model(tmp_path_factory):
    store = tmp_path_factory.mktemp("inference")
    rows = np.arange(60)
    features = pd.DataFrame({
        "Type": np.resize(["L", "M", "H"], len(rows)),
        "Air temperature [K]": 298 + rows * 0.01,
        "Process temperature [K]": 308 + rows * 0.02,
        "Rotational speed [rpm]": 1300 + rows * 3,
        "Torque [Nm]": 20 + rows * 0.4,
        "Tool wear [min]": rows,
    })
    labels = pd.Series((rows % 7 < 2).astype(int))
    model = build_xgboost().fit(features.iloc[:40], labels.iloc[:40])
    validation = features.iloc[40:]
    probabilities = model.predict_proba(validation)
    threshold = float(probabilities[0, 1])

    client = MlflowClient(tracking_uri=tracking_uri(store))
    experiment_id = client.create_experiment("inference test", artifact_location=(store / "artifacts").as_uri())
    params = {"dataset_sha256": BENCHMARK_SHA256, "split_seed": 42, "decision_threshold": threshold}
    tags = {
        "mlflow.source.git.commit": "a" * 40,
        "source.git_dirty": "false",
        "dataset.dvc_pointer": "data/raw/ai4i2020.csv.dvc",
        "dataset.dvc_md5": "b" * 32,
    }
    run_id = client.create_run(experiment_id, tags=tags).info.run_id
    snapshot = ModelSnapshot(model, validation, probabilities, store / "unused.csv")
    bundle = store / "bundle"
    digest = save_model_bundle(bundle, snapshot, run_id, params, tags)
    verify_model_bundle(bundle, digest, run_id, BENCHMARK_SHA256, validation)
    client.log_artifacts(run_id, str(bundle), artifact_path=ARTIFACT_PATH)
    for key, value in params.items():
        client.log_param(run_id, key, value)
    client.set_tag(run_id, MANIFEST_TAG, digest)
    client.set_tag(run_id, "model.verification", "passed")
    client.set_terminated(run_id)
    return client, store, run_id, validation.iloc[[0]], threshold


@pytest.fixture
def configured_model(tracked_model, monkeypatch, tmp_path):
    _, store, run_id, _, _ = tracked_model
    monkeypatch.setenv("MACHINEGUARD_MLFLOW_STORE", str(store))
    monkeypatch.setenv("MACHINEGUARD_MODEL_RUN_ID", run_id)
    monkeypatch.setenv("MACHINEGUARD_PREDICTION_DB", str(tmp_path / "predictions.sqlite3"))
    return tracked_model


def test_prepare_reuses_only_a_verified_run_for_the_checkout_revision(tracked_model, tmp_path):
    script = Path(__file__).resolve().parents[1] / "docker" / "prepare_model.py"
    reusable_run = run_path(str(script))["reusable_run"]
    client, store, run_id, _, _ = tracked_model
    selection = tmp_path / "run-id"
    revision = client.get_run(run_id).data.tags["mlflow.source.git.commit"]
    assert reusable_run(revision, selection, store) is None

    selection.write_text(run_id + "\n", encoding="utf-8")
    assert reusable_run(revision, selection, store) == run_id
    assert reusable_run("f" * 40, selection, store) is None

    selection.write_text("0" * 32 + "\n", encoding="utf-8")
    assert reusable_run(revision, selection, store) is None


def test_health_prediction_parity_and_inclusive_threshold(configured_model):
    _, _, run_id, expected_features, threshold = configured_model
    pd.testing.assert_frame_equal(
        PredictionRequest.model_validate(EXAMPLE).to_model_input(),
        expected_features.reset_index(drop=True),
    )
    with TestClient(create_app()) as client:
        ready = client.get("/health")
        assert ready.status_code == 200
        assert ready.json() == {"status": "ready", "model_run_id": run_id}
        response = client.post("/predict", json=EXAMPLE)
        assert response.status_code == 200
        payload = response.json()
        assert re.fullmatch(r"[a-f0-9]{32}", payload.pop("prediction_id"))
        assert payload.pop("predicted_at").endswith("+00:00")
        assert payload == {
            "failure_probability": threshold,
            "alert": True,
            "decision_threshold": threshold,
            "model_run_id": run_id,
        }
        assert set(client.get("/openapi.json").json()["paths"]) == {
            "/health", "/predict", "/predictions", "/predictions/{prediction_id}", "/predictions/{prediction_id}/feedback",
            "/feedback/quality", "/detect-anomaly", "/explain", "/analyze", "/deployment", "/registry/versions/{version}",
            "/promotions", "/drift", "/analyze/batch", "/machines",
        }


def test_prediction_feedback_history_and_quality_persist(configured_model):
    with TestClient(create_app()) as client:
        assert client.get("/predictions").json()["total"] == 0
        assert client.post("/predict", json={**EXAMPLE, "torque_nm": -1}).status_code == 422
        predictions = [client.post("/predict", json=EXAMPLE).json() for _ in range(4)]
        ids = [prediction["prediction_id"] for prediction in predictions]
        assert len(set(ids)) == 4
        history = client.get("/predictions", params={"limit": 2, "offset": 1}).json()
        assert history["total"] == 4 and len(history["items"]) == 2
        assert history["items"][0]["readings"] == EXAMPLE
        assert client.get("/predictions?limit=101").status_code == 422
        route = f"/predictions/{ids[0]}/feedback"
        label = {"actual_failure": 1, "feedback_source": "demo"}
        assert client.post(route, json={**label, "actual_failure": True}).status_code == 422
        first = client.post(route, json=label).json()
        assert first["actual_failure"] == 1 and first["feedback_at"].endswith("+00:00")
        assert client.post(route, json=label).json() == first
        assert client.post(route, json={**label, "actual_failure": 0}).status_code == 409
        assert client.post(route, json={**label, "feedback_source": "observed"}).status_code == 409
        assert client.post(f"/predictions/{'0' * 32}/feedback", json=label).status_code == 404
        assert client.post(f"/predictions/{ids[1]}/feedback", json={**label, "actual_failure": 0}).status_code == 200
        assert client.post(f"/predictions/{ids[2]}/feedback", json={**label, "feedback_source": "observed"}).status_code == 200
        quality = client.get("/feedback/quality").json()
        assert (quality["total_predictions"], quality["labeled_predictions"], quality["unlabeled_predictions"]) == (4, 3, 1)
        groups = {group["feedback_source"]: group for group in quality["groups"]}
        assert groups["demo"]["status"] == "evaluated" and groups["demo"]["metrics"]["average_precision"] == 0.5
        assert groups["observed"]["status"] == "insufficient_classes" and groups["observed"]["metrics"]["average_precision"] is None

    with TestClient(create_app()) as client:
        assert client.get("/feedback/quality").json() == quality
        assert client.post(route, json=label).json() == first


def test_invalid_payloads_receive_422(configured_model):
    cases = [
        {**EXAMPLE, "machine_type": "other"},
        {**EXAMPLE, "air_temperature_k": 0},
        {**EXAMPLE, "process_temperature_k": "308.8"},
        {**EXAMPLE, "rotational_speed_rpm": 0},
        {**EXAMPLE, "rotational_speed_rpm": 1200.5},
        {**EXAMPLE, "torque_nm": -1},
        {**EXAMPLE, "tool_wear_min": True},
        {**EXAMPLE, "tool_wear_min": 2**63},
        {**EXAMPLE, "tool_wear_min": None},
        {**EXAMPLE, "unexpected": "extra"},
        {key: value for key, value in EXAMPLE.items() if key != "machine_type"},
    ]
    with TestClient(create_app()) as client:
        for payload in cases:
            response = client.post("/predict", json=payload)
            assert response.status_code == 422, payload
            assert response.json()["detail"]

        for value in (float("nan"), float("inf")):
            response = client.post(
                "/predict",
                content=json.dumps({**EXAMPLE, "torque_nm": value}),
                headers={"Content-Type": "application/json"},
            )
            assert response.status_code == 422
            assert response.json()["detail"]
        response = client.post("/predict", content="{", headers={"Content-Type": "application/json"})
        assert response.status_code == 422


def test_metrics_distinguish_predictions_rejections_and_server_errors(configured_model, monkeypatch):
    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as client:
        startup_metrics = client.get("/metrics").text
        for status in ("200", "422", "500"):
            assert f'machineguard_http_requests_total{{route="/predict",status="{status}"}} 0.0' in startup_metrics

        assert client.get("/health").status_code == 200
        assert client.post("/predict", json=EXAMPLE).json()["alert"] is True
        assert client.post("/predict", json={**EXAMPLE, "machine_type": "invalid-demo-value"}).status_code == 422

        def fail_prediction(_features):
            raise RuntimeError("Synthetic inference failure")

        monkeypatch.setattr(app.state.artifact.pipeline, "predict_proba", fail_prediction)
        assert client.post("/predict", json=EXAMPLE).status_code == 500
        assert client.get("/unexpected-demo-path").status_code == 404
        response = client.get("/metrics")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/plain")
        assert "invalid-demo-value" not in response.text and "unexpected-demo-path" not in response.text
        assert client.get("/metrics").text == response.text

    samples = {
        (sample.name, sample.labels.get("route"), sample.labels.get("status")): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    }
    assert samples[("machineguard_http_requests_total", "/health", "200")] == 1
    assert samples[("machineguard_prediction_alerts_total", None, None)] == 1
    for status in ("200", "422", "500"):
        assert samples[("machineguard_http_requests_total", "/predict", status)] == 1
        assert samples[("machineguard_http_request_duration_seconds_count", "/predict", status)] == 1
        assert samples[("machineguard_http_request_duration_seconds_sum", "/predict", status)] > 0


@pytest.mark.parametrize("missing", [True, False])
def test_startup_rejects_missing_or_corrupt_model(configured_model, missing):
    tracking, _, run_id, _, _ = configured_model

    uri = urlsplit(tracking.get_run(run_id).info.artifact_uri)
    artifact = Path(url2pathname(uri.path)) / ARTIFACT_PATH / MODEL_FILE
    original = artifact.read_bytes()
    if missing:
        artifact.unlink()
    else:
        artifact.write_bytes(original + b"changed")
    try:
        with pytest.raises(RuntimeError, match="checksummed manifest"), TestClient(create_app()):
            pytest.fail("The API must reject a missing or corrupt model before serving.")
    finally:
        artifact.write_bytes(original)


def test_startup_requires_verified_run(configured_model, monkeypatch):
    tracking, _, run_id, _, _ = configured_model
    experiment_id = tracking.get_run(run_id).info.experiment_id
    unverified_id = tracking.create_run(experiment_id).info.run_id
    tracking.set_terminated(unverified_id)
    monkeypatch.setenv("MACHINEGUARD_MODEL_RUN_ID", unverified_id)

    with pytest.raises(RuntimeError, match="passed model artifact verification"), TestClient(create_app()):
        pytest.fail("The API must require a verified run before serving.")


def test_registry_deployment_pins_version_and_gate_evidence(configured_model, monkeypatch):
    tracking, store, run_id, _, threshold = configured_model
    run = tracking.get_run(run_id)
    source = f"{run.info.artifact_uri.rstrip('/')}/{ARTIFACT_PATH}"
    manifest = run.data.tags[MANIFEST_TAG]
    tracking.create_registered_model(MODEL_NAME)
    registered = tracking.create_model_version(MODEL_NAME, source, run_id=run_id, tags={MANIFEST_TAG: manifest})
    version = str(registered.version)
    evidence = "evidence/registry/" + "a" * 32 + ".json"
    selection = ModelSelection(run_id, version, evidence)
    report = {
        "model": MODEL_NAME, "version": version, "decision": "eligible", "operation": "bootstrap", "evidence": evidence,
        "candidate": {
            "run_id": run_id, "source": source, "manifest_sha256": manifest,
            "git_commit": run.data.tags["mlflow.source.git.commit"], "dataset_sha256": BENCHMARK_SHA256,
            "split_seed": 42, "decision_threshold": threshold,
        },
    }
    tracking.log_dict(run_id, report, evidence)
    tracking.set_model_version_tag(MODEL_NAME, version, EVIDENCE_TAG, evidence)
    tracking.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, version)
    assert resolve_champion(tracking) == selection

    marker = store / "selected-model"
    marker.write_text(selection.to_text(), encoding="utf-8")
    monkeypatch.delenv("MACHINEGUARD_MODEL_RUN_ID")
    monkeypatch.setenv("MACHINEGUARD_MODEL_SELECTION_PATH", str(marker))
    with TestClient(create_app()) as client:
        assert client.get("/health").json() == {"status": "ready", "model_run_id": run_id, "model_version": version}
        tracking.delete_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS)
        assert client.post("/predict", json=EXAMPLE).json()["model_version"] == version
    with TestClient(create_app()) as client:
        assert client.get("/health").json()["model_version"] == version

    tracking.log_dict(run_id, {**report, "decision": "rejected"}, evidence)
    with pytest.raises(RuntimeError, match="eligible gate evidence"), TestClient(create_app()):
        pytest.fail("A registry deployment must reject altered gate evidence.")


def test_keys_protect_every_route_and_rejections_are_counted(configured_model, tmp_path, monkeypatch):
    keys_file = tmp_path / "keys.json"
    viewer = {"X-API-Key": create_key(keys_file, "reader", "viewer")}
    operator = {"X-API-Key": create_key(keys_file, "writer", "operator")}
    monkeypatch.setenv("MACHINEGUARD_API_KEYS_FILE", str(keys_file))
    app = create_app()
    with TestClient(app) as client:
        for path, operations in app.openapi()["paths"].items():
            for method in operations:
                response = client.request(method, path.replace("{version}", "1").replace("{prediction_id}", "a" * 32))
                assert response.status_code == (200 if path == "/health" else 401), (method, path)
                if method == "post":
                    url = path.replace("{prediction_id}", "a" * 32)
                    assert client.post(url, json=EXAMPLE, headers=viewer).status_code == 403, path
        for path in ("/docs", "/openapi.json"):
            assert client.get(path).status_code == 401
        assert client.post("/predict", json=EXAMPLE, headers=operator).status_code == 200
        assert client.post("/predict", content=b" " * 20_000, headers=operator).status_code == 413
        assert client.get("/predictions", headers=viewer).json()["total"] == 1
        metrics = client.get("/metrics").text
    assert 'machineguard_http_rejections_total{reason="forbidden"} 6.0' in metrics
    assert 'machineguard_http_rejections_total{reason="too_large"} 1.0' in metrics
    # Rejected requests must not change the request counts behind the server error alert.
    assert 'machineguard_http_requests_total{route="/predict",status="200"} 1.0' in metrics
    assert 'route="/predict",status="401"' not in metrics
