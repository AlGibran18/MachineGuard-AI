import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mlflow")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from mlflow import MlflowClient

from src.api.app import create_app
from src.api.schemas import PredictionRequest
from src.data.ai4i import BENCHMARK_SHA256
from src.models.artifacts import (
    ARTIFACT_PATH,
    MANIFEST_TAG,
    MODEL_FILE,
    ModelSnapshot,
    save_model_bundle,
    verify_model_bundle,
)
from src.models.boosting import build_xgboost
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
    run_id = client.create_run(experiment_id).info.run_id
    params = {"dataset_sha256": BENCHMARK_SHA256, "split_seed": 42, "decision_threshold": threshold}
    tags = {
        "mlflow.source.git.commit": "a" * 40,
        "source.git_dirty": "false",
        "dataset.dvc_pointer": "data/raw/ai4i2020.csv.dvc",
        "dataset.dvc_md5": "b" * 32,
    }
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
def configured_model(tracked_model, monkeypatch):
    _, store, run_id, _, _ = tracked_model
    monkeypatch.setenv("MACHINEGUARD_MLFLOW_STORE", str(store))
    monkeypatch.setenv("MACHINEGUARD_MODEL_RUN_ID", run_id)
    return tracked_model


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
        assert response.json() == {
            "failure_probability": threshold,
            "alert": True,
            "decision_threshold": threshold,
            "model_run_id": run_id,
        }
        assert set(client.get("/openapi.json").json()["paths"]) == {"/health", "/predict"}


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
