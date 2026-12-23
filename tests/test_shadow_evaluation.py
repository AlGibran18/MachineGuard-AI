import csv
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mlflow")

from mlflow import MlflowClient

from src import approve_feedback, evaluate_canary, evaluate_shadow, staging_deployment, train_feedback, validate_feedback
from src.api.canary import CanaryConfig
from src.api import staging as staging_api
from src.data.ai4i import BENCHMARK_SHA256
from src.data.feedback_snapshots import create_snapshot
from src.export_feedback import METADATA
from src.features.preprocessing import DataPartition
from src.features.schema import FEATURE_COLUMNS, TARGET_COLUMN
from src.model_registry import MODEL_NAME
from src.models.artifacts import MANIFEST_TAG, ModelArtifact
from src.models.deployment import ModelSelection
from src.models.feedback_artifacts import load_feedback_candidate
from src.models import shadow_evidence
from src.track_experiment import tracking_uri
from fastapi.testclient import TestClient


class ExampleModel:
    classes_ = (0, 1)

    def __init__(self, *, reverse=False, fail=False):
        self.reverse = reverse
        self.fail = fail
        self.calls = 0

    def predict_proba(self, data):
        self.calls += len(data)
        if self.fail:
            raise RuntimeError("Simulated inference failure")
        score = np.where(data["Torque [Nm]"] > 40, 0.9, 0.1)
        if self.reverse:
            score = 1 - score
        return np.column_stack((1 - score, score))


def sample_partition():
    values = [["L", 333.0, 343.0, 1500, torque, 5] for torque in (5, 85, 6, 86)]
    return DataPartition(pd.DataFrame(values, columns=FEATURE_COLUMNS), pd.Series([0, 1, 0, 1]))


def test_paired_replay_gate_and_alert_agreement():
    data = sample_partition()
    primary, shadow = ExampleModel(), ExampleModel()
    report = evaluate_shadow.replay_shadow(data, ModelArtifact(primary, 0.5), ModelArtifact(shadow, 0.5))
    assert primary.calls == shadow.calls == 4
    assert report["alert_agreement"] == {"both_alert": 2, "champion_only": 0, "challenger_only": 0,
                                         "both_clear": 2, "agreement_rate": 1.0}
    assert report["models"]["champion"]["metrics"]["average_precision"] == 1.0
    assert report["models"]["challenger"]["latency_ms"]["p95"] >= 0
    assert evaluate_shadow.comparison_failures(report) == []

    weak = evaluate_shadow.replay_shadow(data, ModelArtifact(primary, 0.5), ModelArtifact(ExampleModel(reverse=True), 0.5))
    assert weak["alert_agreement"]["agreement_rate"] == 0.0
    assert weak["challenger_minus_champion"]["recall"] == -1.0
    assert evaluate_shadow.comparison_failures(weak)


def test_challenger_error_does_not_change_champion_results():
    data = sample_partition()
    primary, bad = ExampleModel(), ExampleModel(fail=True)
    report = evaluate_shadow.replay_shadow(data, ModelArtifact(primary, 0.5), ModelArtifact(bad, 0.5))
    assert primary.calls == bad.calls == 4
    assert report["models"]["champion"]["completed"] == 4
    assert report["models"]["champion"]["metrics"]["recall"] == 1
    assert report["models"]["challenger"]["completed"] == 0
    assert report["models"]["challenger"]["error_types"] == {"RuntimeError": 4}
    assert report["models"]["challenger"]["metrics"] is None
    assert report["alert_agreement"] is None
    assert evaluate_shadow.comparison_failures(report)


def test_independence_checks_ids_and_exact_predictors_separately():
    original = [("L", 333, 343, 1500, 5, 5, 0)]
    altered = [("L", 334, 343, 1500, 5, 5, 0)]
    with pytest.raises(ValueError, match="prediction IDs"):
        evaluate_shadow.require_independent_cohort(original, {"id"}, altered, {"id"})
    with pytest.raises(ValueError, match="predictor groups"):
        evaluate_shadow.require_independent_cohort(original, {"id"}, original, {"other"})
    evaluate_shadow.require_independent_cohort(original, {"id"}, altered, {"other"})


def fixture_export(path, *, offset=0, source="demo"):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([*FEATURE_COLUMNS, TARGET_COLUMN, *METADATA])
        for index in range(160):
            label = index % 2
            writer.writerow(["L", 333.0 + offset, 343.0 + offset, 1500, 5 + index / 100 + 80 * label, 5, label,
                             f"{index + 1000 * offset:032x}", "2026-01-01T00:00:00+00:00",
                             "2026-01-01T01:00:00+00:00", source, "a" * 32, "1", 0.8, 0.5, True])


def test_registered_candidate_reverification_and_mlflow_shadow_evidence(tmp_path, monkeypatch):
    benchmark = tmp_path / "benchmark.csv"
    benchmark_data = pd.DataFrame([["L", 300.0, 310.0, 1500, 20.0, 5]], columns=FEATURE_COLUMNS)
    monkeypatch.setattr(validate_feedback, "load_dataset", lambda _: (benchmark_data, BENCHMARK_SHA256))
    lineage = {"mlflow.source.git.commit": "a" * 40, "source.git_dirty": "false"}
    monkeypatch.setattr(train_feedback, "source_tags", lambda _: lineage)
    monkeypatch.setattr(evaluate_shadow, "source_tags", lambda _: lineage)
    snapshots, tracking = tmp_path / "snapshots", tmp_path / "tracking"
    training, evaluation = tmp_path / "training.csv", tmp_path / "evaluation.csv"
    fixture_export(training)
    fixture_export(evaluation, offset=1)
    training_id = create_snapshot(training, snapshots, benchmark)["snapshot_id"]
    evaluation_id = create_snapshot(evaluation, snapshots, benchmark)["snapshot_id"]
    observed = tmp_path / "observed.csv"
    fixture_export(observed, offset=2, source="observed")
    observed_id = create_snapshot(observed, snapshots, benchmark)["snapshot_id"]
    with pytest.raises(ValueError, match="observed-review"):
        evaluate_shadow.evaluate_shadow(observed_id, "1", snapshots, benchmark, tracking, tmp_path)
    candidate = train_feedback.train_feedback(training_id, snapshots, benchmark, tracking, tmp_path, allow_demo=True)
    assert candidate["decision"] == "eligible"
    client = MlflowClient(tracking_uri=tracking_uri(tracking))
    verified = load_feedback_candidate(client, "demo", "1", snapshots, benchmark)
    assert verified.identity["training_snapshot_id"] == training_id
    assert len(verified.training_prediction_ids) == 160

    # Use a pinned primary fixture here. The workflow exercises the actual AI4I registry champion.
    primary = ModelArtifact(ExampleModel(reverse=True), 0.5)
    selection = ModelSelection("a" * 32, "4", "evidence/registry/" + "a" * 32 + ".json")
    monkeypatch.setattr(evaluate_shadow, "resolve_champion", lambda _: selection)
    original_get_run = MlflowClient.get_run
    def get_run(self, run_id):
        if run_id == selection.run_id:
            return SimpleNamespace(data=SimpleNamespace(tags={MANIFEST_TAG: "b" * 64}))
        return original_get_run(self, run_id)
    monkeypatch.setattr(MlflowClient, "get_run", get_run)
    monkeypatch.setattr(evaluate_shadow, "load_serving_artifact", lambda *_: primary)
    monkeypatch.setattr(evaluate_shadow.ModelRegistry, "champion_version", lambda _: "4")
    monkeypatch.setattr(shadow_evidence, "resolve_champion", lambda _: selection)
    monkeypatch.setattr(shadow_evidence, "load_serving_artifact", lambda *_: primary)
    monkeypatch.setattr(approve_feedback, "source_tags", lambda _: lineage)
    monkeypatch.setattr(staging_deployment, "resolve_champion", lambda _: selection)

    with pytest.raises(ValueError, match="allow-demo"):
        evaluate_shadow.evaluate_shadow(evaluation_id, "1", snapshots, benchmark, tracking, tmp_path)
    with pytest.raises(ValueError, match="repeats prediction IDs"):
        evaluate_shadow.evaluate_shadow(training_id, "1", snapshots, benchmark, tracking, tmp_path, allow_demo=True)
    report = evaluate_shadow.evaluate_shadow(evaluation_id, "1", snapshots, benchmark, tracking, tmp_path, allow_demo=True)
    assert report["decision"] == "eligible_for_review"
    assert report["observations"] == 160 and report["champion_after"] == "4"
    assert report["replay"]["models"]["champion"]["completed"] == 160
    assert report["replay"]["models"]["challenger"]["completed"] == 160
    run = client.get_run(report["run_id"])
    assert run.info.status == "FINISHED" and run.data.params["evaluation_snapshot_id"] == evaluation_id
    evidence = client.download_artifacts(report["run_id"], "evidence/shadow-evaluation.json")
    with open(evidence, encoding="utf-8") as file:
        assert json.load(file) == report
    assert not client.search_registered_models(f"name = '{MODEL_NAME}'")
    assert len(client.search_model_versions(f"name = '{candidate['registry_model']}'")) == 1

    with pytest.raises(ValueError, match="completed approved selection"):
        staging_deployment.prepare_staging(tracking, snapshots, benchmark, "demo", allow_demo=True)
    event = approve_feedback.execute_decision(tracking, snapshots, benchmark, tmp_path, "demo", "approve",
                                              "real-evidence", "reviewer", "Independent cohort reviewed", report["run_id"])
    staged = approve_feedback.approval_status(tracking, "demo", snapshots, benchmark, stage=True)
    assert staged["staging_status"] == "ready_for_staging"
    assert staged["selection"]["approval_run_id"] == event["run_id"]
    assert staged["alias_version"] == "1"

    prepared = staging_deployment.prepare_staging(tracking, snapshots, benchmark, "demo", allow_demo=True)
    proof = prepared["selection"]["proof"]
    canary_config = CanaryConfig(percentage=10, allow_demo=True,
                                 champion={"model_run_id": proof["champion"]["run_id"],
                                           "model_version": proof["champion"]["model_version"],
                                           "decision_threshold": proof["champion"]["decision_threshold"]},
                                 challenger={**prepared["identity"], "decision_threshold": prepared["expected"]["decision_threshold"]})
    monkeypatch.setattr(evaluate_canary, "load_dataset", lambda _: (benchmark_data, BENCHMARK_SHA256))
    prior, excluded, valid, binding = evaluate_canary.rollout_lineage(client, tracking, snapshots, benchmark, canary_config)
    assert valid and prior["training_snapshot_id"] == training_id and prior["evaluation_snapshot_id"] == evaluation_id
    assert len(excluded) == 321 and binding == prepared["selection"]
    monkeypatch.setenv("MACHINEGUARD_STAGING_SOURCE", "demo")
    monkeypatch.setenv("MACHINEGUARD_STAGING_ALLOW_DEMO", "1")
    monkeypatch.setenv("MACHINEGUARD_STAGING_SELECTION", json.dumps(prepared["selection"]))
    monkeypatch.setenv("MACHINEGUARD_STAGING_STORE", str(tracking))
    monkeypatch.setenv("MACHINEGUARD_STAGING_SNAPSHOTS", str(snapshots))
    monkeypatch.setenv("MACHINEGUARD_STAGING_DATA", str(benchmark))
    with TestClient(staging_api.create_app()) as api:
        health = api.get("/health")
        assert health.status_code == 200 and health.json() == {"status": "ready", **prepared["identity"]}
        response = api.post("/predict", json=prepared["probe"])
        assert response.status_code == 200
        assert response.json() == {**prepared["identity"], **prepared["expected"]}
        explained = api.post("/explain", json=prepared["probe"]).json()
        explanation = explained.pop("explanation")
        assert explained == response.json()
        assert explanation["model_family"] == prepared["selection"]["proof"]["challenger"]["model_family"]
        assert api.post("/analyze", json=prepared["probe"]).json() == {
            "prediction": response.json(), "explanation": explanation,
        }
        assert api.post("/predict", json={}).status_code == 422
        assert api.get("/predictions").status_code == 404
        with monkeypatch.context() as patch:
            patch.setattr(staging_deployment, "resolve_champion", lambda _: ModelSelection(selection.run_id, "5", selection.gate_evidence))
            assert api.get("/health").status_code == 503
        approve_feedback.execute_decision(tracking, snapshots, benchmark, tmp_path, "demo", "revoke",
                                          "withdraw-staging", "reviewer", "Withdraw demo stage")
        assert api.get("/health").status_code == 503
        for route in ("/predict", "/explain", "/analyze"):
            assert api.post(route, json=prepared["probe"]).status_code == 503
        with pytest.raises(RuntimeError, match="completed approved selection"):
            with TestClient(staging_api.create_app()):
                pass
        approve_feedback.execute_decision(tracking, snapshots, benchmark, tmp_path, "demo", "rollback",
                                          "restore-staging", "reviewer", "Restore demo stage")
        assert api.get("/health").status_code == 200
        assert api.post("/predict", json=prepared["probe"]).json() == response.json()
    with monkeypatch.context() as patch:
        patch.setenv("MACHINEGUARD_STAGING_SELECTION", json.dumps({"approval_run_id": "wrong"}))
        with pytest.raises(RuntimeError, match="pinned staging selection"):
            with TestClient(staging_api.create_app()):
                pass
    altered = {**report, "observations": 1}
    client.log_dict(report["run_id"], altered, "evidence/shadow-evaluation.json")
    with pytest.raises(ValueError, match="recorded shadow metrics"):
        approve_feedback.approval_status(tracking, "demo", snapshots, benchmark, stage=True)
    client.log_dict(report["run_id"], report, "evidence/shadow-evaluation.json")
    newer = ModelSelection(selection.run_id, "5", selection.gate_evidence)
    with monkeypatch.context() as patch:
        patch.setattr(shadow_evidence, "resolve_champion", lambda _: newer)
        with pytest.raises(ValueError, match="stale champion"):
            approve_feedback.approval_status(tracking, "demo", snapshots, benchmark, stage=True)

    monkeypatch.setattr(evaluate_shadow.ModelRegistry, "champion_version", lambda _: "5")
    stale = evaluate_shadow.evaluate_shadow(evaluation_id, "1", snapshots, benchmark, tracking, tmp_path, allow_demo=True)
    assert stale["decision"] == "incomplete" and stale["champion_after"] == "5"
    assert any("champion changed" in reason for reason in stale["gate_failures"])

    client.log_dict(candidate["run_id"], {}, "evidence/model-sha256.json")
    with pytest.raises(ValueError, match="checksums"):
        load_feedback_candidate(client, "demo", "1", snapshots, benchmark)
