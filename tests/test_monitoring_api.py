"""Check history filters, prediction details, drift, and registry evidence through the API and its stores."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest

pytest.importorskip("mlflow")

from fastapi.testclient import TestClient
from mlflow import MlflowClient

from src import final_promotion as final
from src.api import app as serving
from src.api.deployment import source_promotions, version_detail
from src.api.schemas import DRIFT_UNAVAILABLE, EXPLANATION_UNAVAILABLE, OTHER_MODEL
from src.data.ai4i import BENCHMARK_SHA256
from src.model_registry import EVIDENCE_TAG, MODEL_NAME
from src.monitoring import live_drift
from src.prepare_detector import drift_reference_recorded, existing_detector, prepare_drift_reference
from src.track_experiment import tracking_uri
from tests.test_analysis_api import detector, splits, store  # noqa: F401
from tests.test_final_promotion import promote, registry as final_registry, rollback  # noqa: F401
from tests.test_inference_api import EXAMPLE, configured_model, tracked_model  # noqa: F401
from tests.test_model_registry import registry as benchmark_registry  # noqa: F401


@pytest.fixture
def drift_reference(splits, monkeypatch):  # noqa: F811
    monkeypatch.setattr(serving, "load_drift_reference", lambda _client, _run_id: splits.train.X)


def change(path, statement, *values):
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(statement, values)


def test_history_filters_combine_and_reject_unknown_values(configured_model, detector, tmp_path):  # noqa: F811
    database = tmp_path / "predictions.sqlite3"
    with TestClient(serving.create_app()) as client:
        plain = client.post("/predict", json=EXAMPLE).json()["prediction_id"]
        checked = [client.post("/analyze", json=EXAMPLE).json()["prediction"]["prediction_id"] for _ in range(3)]
        change(database, "UPDATE predictions SET alert = 0, failure_probability = 0, "
                         "predicted_at = '2026-01-01T23:59:59.999999+00:00' WHERE prediction_id = ?", plain)
        change(database, "UPDATE predictions SET alert = 1, failure_probability = 1, is_anomaly = 1, "
                         "predicted_at = '2026-01-02T00:00:00.000000+00:00' "
                         "WHERE prediction_id = ?", checked[0])
        change(database, "UPDATE predictions SET alert = 1, failure_probability = 1, is_anomaly = 0 "
                         "WHERE prediction_id IN (?, ?)", *checked[1:])
        for prediction_id, actual in ((checked[0], 1), (checked[1], 0)):
            client.post(f"/predictions/{prediction_id}/feedback", json={"actual_failure": actual, "feedback_source": "demo"})

        def found(**filters):
            history = client.get("/predictions", params=filters).json()
            assert history["total"] == len(history["items"])
            return {item["prediction_id"] for item in history["items"]}

        assert found() == {plain, *checked}
        assert (found(alert=True), found(alert=False)) == (set(checked), {plain})
        assert (found(anomaly="flagged"), found(anomaly="in_range")) == ({checked[0]}, set(checked[1:]))
        assert found(anomaly="not_checked") == {plain}
        assert (found(outcome="missing"), found(outcome="recorded")) == ({plain, checked[2]}, set(checked[:2]))
        assert (found(outcome="failure"), found(outcome="no_failure")) == ({checked[0]}, {checked[1]})
        assert found(date_to="2026-01-01") == {plain}
        assert found(date_from="2026-01-02", date_to="2026-01-02") == {checked[0]}
        assert found(alert=True, anomaly="in_range", outcome="missing") == {checked[2]}
        assert found(alert=False, anomaly="flagged") == set()
        for filters in ({"outcome": "other"}, {"anomaly": "yes"}, {"date_from": "yesterday"}):
            assert client.get("/predictions", params=filters).status_code == 422


def test_detail_explains_only_predictions_of_the_loaded_model(configured_model, detector, tmp_path):  # noqa: F811
    database = tmp_path / "predictions.sqlite3"
    with TestClient(serving.create_app()) as client:
        analysis = client.post("/analyze", json=EXAMPLE).json()
        route = f"/predictions/{analysis['prediction']['prediction_id']}"
        detail = client.get(route).json()
        assert detail["readings"] == EXAMPLE and detail["explanation"] == analysis["explanation"]
        assert detail["explanation_error"] is None and detail["actual_failure"] is None
        assert {name: detail[name] for name in ("anomaly_threshold", "detector_version", "detector_run_id")} == {
            name: analysis["anomaly"][name] for name in ("anomaly_threshold", "detector_version", "detector_run_id")}

        change(database, "UPDATE predictions SET failure_probability = 0.999, alert = 1")
        changed = client.get(route).json()
        assert changed["explanation"] is None and changed["explanation_error"] == EXPLANATION_UNAVAILABLE
        change(database, "UPDATE predictions SET model_run_id = 'earlier-run'")
        earlier = client.get(route).json()
        assert earlier["explanation"] is None and earlier["explanation_error"] == OTHER_MODEL
        assert earlier["readings"] == EXAMPLE

        assert client.get(f"/predictions/{'0' * 32}").status_code == 404
        assert client.get("/predictions/not-an-id").status_code == 422


def test_drift_needs_enough_predictions_of_the_served_model(configured_model, detector, drift_reference, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(live_drift, "MINIMUM_PREDICTIONS", 5)
    with TestClient(serving.create_app()) as client:
        empty = client.get("/drift").json()
        assert (empty["status"], empty["predictions"], empty["features"]) == ("insufficient_data", 0, [])
        for _ in range(5):
            client.post("/predict", json={**EXAMPLE, "tool_wear_min": 5000})
        report = client.get("/drift").json()
        assert (report["status"], report["predictions"], report["reference_observations"]) == ("evaluated", 5, 80)
        features = {item["feature"]: item for item in report["features"]}
        assert set(features) == {*EXAMPLE, "failure_probability"}
        assert features["machine_type"]["metric"] == "total_variation"
        assert features["tool_wear_min"]["exceeds_limit"] and features["tool_wear_min"]["distance"] > 4000

        change(tmp_path / "predictions.sqlite3", "UPDATE predictions SET model_run_id = 'earlier-run'")
        assert client.get("/drift").json()["predictions"] == 0


def test_training_like_predictions_stay_below_the_drift_limit(splits):  # noqa: F811
    class Constant:
        def predict_proba(self, inputs):
            return np.full((len(inputs), 2), 0.5)

    monitor = live_drift.DriftMonitor(splits.train.X, type("Artifact", (), {"pipeline": Constant()}))
    limits = monitor.sampling_limits(40)
    assert limits == monitor.sampling_limits(40)
    even = monitor.reference.iloc[::2]
    measured = live_drift.distances(monitor.reference, even)
    assert all(measured[name] <= limits[name] for name in measured)


def test_drift_is_unavailable_without_its_reference(configured_model, detector):  # noqa: F811
    with TestClient(serving.create_app()) as client:
        response = client.get("/drift")
        assert response.status_code == 503 and response.json()["detail"] == DRIFT_UNAVAILABLE
        assert client.post("/analyze", json=EXAMPLE).status_code == 200


def test_drift_reference_is_bound_to_its_checksum(store, splits, tmp_path, monkeypatch, capsys):  # noqa: F811
    client, reference = MlflowClient(tracking_uri=tracking_uri(store)), existing_detector(store)
    with pytest.raises(ValueError, match="no drift reference"):
        live_drift.load_drift_reference(client, reference.run_id)
    prepare_drift_reference(store, reference, tmp_path / "missing.csv")
    assert "Drift monitoring stays unavailable" in capsys.readouterr().err
    assert not drift_reference_recorded(store, reference)

    monkeypatch.setattr("src.prepare_detector.load_dataset", lambda _path: (None, BENCHMARK_SHA256))
    monkeypatch.setattr("src.prepare_detector.split_dataset", lambda _data: splits)
    prepare_drift_reference(store, reference, tmp_path / "benchmark.csv")
    assert drift_reference_recorded(store, reference)
    loaded = live_drift.load_drift_reference(client, reference.run_id)
    assert loaded.to_dict("list") == splits.train.X.to_dict("list")
    client.log_text(reference.run_id, "{}", live_drift.REFERENCE_ARTIFACT)
    with pytest.raises(ValueError, match="checksum"):
        live_drift.load_drift_reference(client, reference.run_id)


def test_version_detail_reports_the_latest_verified_gate_decision(benchmark_registry):  # noqa: F811
    registry, assessments = benchmark_registry
    baseline, weak, _ = assessments
    first = registry.register(baseline)["version"]
    registry.bootstrap(first)
    second = registry.register(weak)["version"]
    rejection = registry.promote(second)

    initial = version_detail(registry.client, first).evidence
    assert (initial.operation, initial.compared_with, initial.champion_metrics) == ("bootstrap", None, None)
    detail = version_detail(registry.client, second)
    assert (detail.run_id, detail.evidence.path, detail.evidence.decision) == (weak, rejection["evidence"], "rejected")
    assert detail.evidence.reasons == rejection["reasons"] and detail.evidence.compared_with == first
    assert detail.evidence.metrics["average_precision"] == 0.38
    assert detail.evidence.champion_metrics["average_precision"] == 0.76

    path = registry.client.get_model_version(MODEL_NAME, first).tags[EVIDENCE_TAG]
    registry.client.set_model_version_tag(MODEL_NAME, second, EVIDENCE_TAG, path)
    changed = version_detail(registry.client, second)
    assert changed.evidence is None and "could not be verified" in changed.evidence_error
    assert version_detail(registry.client, "99") is None


def test_registry_routes_report_missing_versions(configured_model):  # noqa: F811
    with TestClient(serving.create_app()) as client:
        assert client.get("/registry/versions/1").status_code == 404
        assert client.get("/registry/versions/0").status_code == 422
        assert [(item["source"], item["status"]) for item in client.get("/promotions").json()] == [
            ("demo", "none"), ("observed", "none")]
        assert client.post("/promotions").status_code == 405


def test_promotion_state_follows_the_final_journal(final_registry):  # noqa: F811
    path, client, latest = final_registry

    def demo():
        return next(item for item in source_promotions(client, path) if item.source == "demo")

    # The observed alias has no journal entry, so it must not look like a completed promotion.
    assert next(item for item in source_promotions(client, path) if item.source == "observed").status == "inconsistent"
    assert demo().status == "none"
    first = promote(final_registry, "first")
    state = demo()
    assert (state.status, state.production_version, state.promotion_id) == ("production", "1", first["after"]["promotion_id"])
    assert state.approval_run_id == "c" * 32 and [item.percentage for item in state.reviews] == [10, 25, 50]
    latest["version"] = "2"
    promote(final_registry, "second")
    rollback(final_registry, "restore")
    state = demo()
    assert state.promotion_id == first["after"]["promotion_id"]
    assert [(item.action, item.model_version) for item in state.decisions if item.state == "applied"] == [
        ("rollback", "1"), ("promote", "2"), ("promote", "1")]
    assert "reviewer" not in state.model_dump_json()
    client.set_registered_model_alias(state.registry_model, final.PRODUCTION_ALIAS, "2")
    assert demo().status == "inconsistent"
