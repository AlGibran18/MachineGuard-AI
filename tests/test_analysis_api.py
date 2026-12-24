import json
import math
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mlflow")

from fastapi.testclient import TestClient
from mlflow import MlflowClient
from scipy.special import expit

from src import prepare_detector
from src.anomaly import artifacts
from src.anomaly.artifacts import (
    ARTIFACT_PATH, DETECTOR_FILE, DETECTOR_MODEL, REFERENCE_ALIAS, load_reference_detector, record_detector,
)
from src.anomaly.isolation_forest import fit_isolation_forest
from src.api import app as serving
from src.api.deployment import registry_state
from src.api.schemas import DETECTOR_UNAVAILABLE, EXPLANATION_UNAVAILABLE, REGISTRY_UNAVAILABLE, PredictionRequest
from src.features.preprocessing import DataPartition, DataSplits
from src.features.physics import PHYSICAL_FEATURES
from src.model_registry import CHAMPION_ALIAS, MODEL_NAME
from src.models.boosting import build_raw_xgboost, build_xgboost
from src.models.explainability import explain_observation
from src.models.logistic import build_logistic_baseline
from src.prepare_detector import existing_detector, fit_benchmark_detector
from src.track_experiment import tracking_uri
from tests.test_inference_api import EXAMPLE, configured_model, tracked_model  # noqa: F401


TAGS = {"mlflow.source.git.commit": "a" * 40, "source.git_dirty": "false"}
ROUTES = ("/detect-anomaly", "/explain", "/analyze")


@pytest.fixture(scope="module")
def splits():
    rows = np.arange(120)
    features = pd.DataFrame({
        "Type": np.resize(["L", "M", "H"], len(rows)),
        "Air temperature [K]": 298 + rows * 0.01,
        "Process temperature [K]": 308 + rows * 0.02,
        "Rotational speed [rpm]": 1300 + rows * 3,
        "Torque [Nm]": 20 + rows * 0.4,
        "Tool wear [min]": rows,
    })
    labels = pd.Series((rows % 7 < 2).astype(int))
    parts = [DataPartition(features.iloc[part], labels.iloc[part]) for part in (slice(80), slice(80, 100), slice(100, 120))]
    return DataSplits(*parts)


@pytest.fixture
def store(tmp_path, splits):
    record_detector(tmp_path / "store", fit_isolation_forest(splits.train), splits, TAGS)
    return tmp_path / "store"


def stored_bundle(store: Path) -> Path:
    client = MlflowClient(tracking_uri=tracking_uri(store))
    run = client.get_run(client.get_model_version_by_alias(DETECTOR_MODEL, REFERENCE_ALIAS).run_id)
    return Path(url2pathname(urlsplit(run.info.artifact_uri).path)) / ARTIFACT_PATH


def test_reloaded_detector_matches_the_fitted_detector(store, splits):
    fitted = fit_isolation_forest(splits.train)
    reference = load_reference_detector(MlflowClient(tracking_uri=tracking_uri(store)))
    assert reference.version == "1" and reference.detector.threshold == fitted.threshold
    np.testing.assert_array_equal(reference.detector.score(splits.test.X), fitted.score(splits.test.X))


def test_prepare_reuses_a_verified_detector_without_reading_the_dataset(store, tmp_path, monkeypatch, capsys):
    arguments = ["prepare_detector", "--store", str(store), "--data", str(tmp_path / "missing.csv")]
    monkeypatch.setattr("sys.argv", arguments)
    prepare_detector.main()
    result = json.loads(capsys.readouterr().out)
    assert result["reused"] and result["version"] == "1"


def test_changed_detector_file_is_rejected_before_deserialization(store, monkeypatch):
    path = stored_bundle(store) / DETECTOR_FILE
    path.write_bytes(path.read_bytes() + b"changed")
    monkeypatch.setattr(artifacts.skops.io, "load", lambda *_args, **_kwargs: pytest.fail("Loaded an unverified file."))
    with pytest.raises(ValueError, match="checksummed manifest"):
        load_reference_detector(MlflowClient(tracking_uri=tracking_uri(store)))
    assert existing_detector(store) is None


def test_detector_from_other_library_versions_is_replaced(store, splits, monkeypatch):
    current = artifacts.detector_dependencies()
    monkeypatch.setattr(artifacts, "detector_dependencies", lambda: {**current, "scikit-learn": "0.0"})
    assert existing_detector(store) is None
    replacement = record_detector(store, fit_isolation_forest(splits.train), splits, TAGS)
    assert replacement.version == "2"


def test_registry_binding_must_match_the_verified_run(store):
    client = MlflowClient(tracking_uri=tracking_uri(store))
    client.set_model_version_tag(DETECTOR_MODEL, "1", artifacts.MANIFEST_TAG, "0" * 64)
    with pytest.raises(ValueError, match="does not match its verified run"):
        load_reference_detector(client)


def test_benchmark_reproduction_rejects_other_data(splits):
    with pytest.raises(ValueError, match="does not reproduce the benchmark"):
        fit_benchmark_detector(splits)


@pytest.mark.parametrize("build,method,calculated", [
    (build_xgboost, "exact_tree_shap", PHYSICAL_FEATURES), (build_raw_xgboost, "exact_tree_shap", ()),
    (build_logistic_baseline, "linear_log_odds", ()),
])
def test_explanations_reconstruct_each_model_family(splits, build, method, calculated):
    pipeline = build().fit(splits.train.X, splits.train.y)
    for position in range(len(splits.validation.X)):
        row = splits.validation.X.iloc[[position]]
        probability = float(pipeline.predict_proba(row)[0, 1])
        result = explain_observation(pipeline, row, probability)
        assert result.method == method and list(result.contributions) == [*row.columns, *calculated]
        assert len(result.encoded_contributions) == 8 + len(calculated)
        for contributions in (result.contributions, result.encoded_contributions):
            assert result.base_margin + sum(contributions.values()) == pytest.approx(result.raw_margin, rel=1e-6, abs=2e-5)
        assert expit(result.raw_margin) == pytest.approx(probability, abs=1e-6)
    with pytest.raises(ValueError, match="served failure score"):
        explain_observation(pipeline, row, 1 - probability if abs(probability - 0.5) > 0.01 else 0.0)


@pytest.fixture
def detector(monkeypatch, store):
    reference = load_reference_detector(MlflowClient(tracking_uri=tracking_uri(store)))
    monkeypatch.setattr(serving, "load_reference_detector", lambda _client: reference)
    return reference


def test_analysis_routes_agree_with_prediction_and_detector(configured_model, detector):  # noqa: F811
    run_id = configured_model[2]
    with TestClient(serving.create_app()) as client:
        predicted = client.post("/predict", json=EXAMPLE).json()
        anomaly = client.post("/detect-anomaly", json=EXAMPLE).json()
        expected = float(detector.detector.score(PredictionRequest(**EXAMPLE).to_model_input())[0])
        assert anomaly["anomaly_score"] == expected
        assert anomaly["is_anomaly"] == (expected >= detector.detector.threshold)
        assert (anomaly["detector_run_id"], anomaly["detector_version"]) == (detector.run_id, "1")

        explained = client.post("/explain", json=EXAMPLE).json()
        explanation = explained["explanation"]
        assert explained["model_run_id"] == run_id
        assert explained["failure_probability"] == predicted["failure_probability"]
        values = {item["feature"]: item["value"] for item in explanation["contributions"]}
        assert {name: values.pop(name) for name in EXAMPLE} == EXAMPLE
        assert values == {
            "mechanical_power_w": pytest.approx(EXAMPLE["torque_nm"] * EXAMPLE["rotational_speed_rpm"] * 2 * math.pi / 60, abs=1e-4),
            "temperature_difference_k": pytest.approx(EXAMPLE["process_temperature_k"] - EXAMPLE["air_temperature_k"], abs=1e-4),
            "torque_wear_load_min_nm": pytest.approx(EXAMPLE["torque_nm"] * EXAMPLE["tool_wear_min"], abs=1e-4),
        }
        sizes = [abs(item["contribution"]) for item in explanation["contributions"]]
        assert sizes == sorted(sizes, reverse=True)
        assert client.get("/predictions").json()["total"] == 1

        analysis = client.post("/analyze", json=EXAMPLE).json()
        assert set(analysis) == {"prediction", "explanation", "anomaly"}
        assert analysis["explanation"] == explanation and analysis["anomaly"] == anomaly
        history = client.get("/predictions").json()
        assert history["total"] == 2
        latest, plain = history["items"]
        assert latest["prediction_id"] == analysis["prediction"]["prediction_id"]
        assert (latest["anomaly_score"], latest["is_anomaly"]) == (anomaly["anomaly_score"], anomaly["is_anomaly"])
        assert (plain["anomaly_score"], plain["is_anomaly"]) == (None, None)
        for route in ROUTES:
            assert client.post(route, json={**EXAMPLE, "torque_nm": -1}).status_code == 422
        metrics = client.get("/metrics").text
        assert 'machineguard_http_requests_total{route="/analyze",status="200"} 1.0' in metrics


def test_missing_detector_preserves_predictions(configured_model):  # noqa: F811
    with TestClient(serving.create_app()) as client:
        response = client.post("/detect-anomaly", json=EXAMPLE)
        assert response.status_code == 503 and response.json()["detail"] == DETECTOR_UNAVAILABLE
        assert client.post("/predict", json=EXAMPLE).status_code == 200
        analysis = client.post("/analyze", json=EXAMPLE).json()
        assert "anomaly" not in analysis and analysis["anomaly_error"] == DETECTOR_UNAVAILABLE
        assert analysis["explanation"]


def test_unverified_explanation_is_withheld_without_losing_the_prediction(configured_model, detector, monkeypatch):  # noqa: F811
    def reject(*_args):
        raise ValueError("Synthetic explanation failure")

    monkeypatch.setattr("src.api.analysis.explain_observation", reject)
    with TestClient(serving.create_app()) as client:
        response = client.post("/explain", json=EXAMPLE)
        assert response.status_code == 503 and response.json()["detail"] == EXPLANATION_UNAVAILABLE
        analysis = client.post("/analyze", json=EXAMPLE).json()
        assert "explanation" not in analysis and analysis["explanation_error"] == EXPLANATION_UNAVAILABLE
        assert analysis["prediction"]["prediction_id"] and analysis["anomaly"]


def test_deployment_describes_the_served_model_and_registry(configured_model, detector, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MACHINEGUARD_IMAGE_REVISION", "a" * 40)
    with TestClient(serving.create_app()) as client:
        body = client.get("/deployment").json()
        assert body["image_revision"] == "a" * 40
        assert (body["model"]["run_id"], body["model"]["version"]) == (configured_model[2], None)
        assert body["model"]["decision_threshold"] == client.post("/predict", json=EXAMPLE).json()["decision_threshold"]
        assert (body["detector"]["run_id"], body["detector"]["version"]) == (detector.run_id, "1")
        assert body["registry"]["champion"] is None and body["registry"]["versions"] == []

        monkeypatch.setattr("src.api.deployment.registry_state", lambda _client: (_ for _ in ()).throw(OSError("locked")))
        body = client.get("/deployment")
        assert body.status_code == 200 and body.json()["registry"] is None
        assert body.json()["registry_error"] == REGISTRY_UNAVAILABLE


def test_registry_state_follows_the_champion_alias(tmp_path):
    client = MlflowClient(tracking_uri=tracking_uri(tmp_path))
    assert registry_state(client).versions == []
    client.create_registered_model(MODEL_NAME)
    for _ in range(2):
        client.create_model_version(MODEL_NAME, source=str(tmp_path / "model"))
    client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, "1")
    state = registry_state(client)
    assert state.champion == "1" and [item.version for item in state.versions] == ["2", "1"]
