import json
from pathlib import Path

import pytest

pytest.importorskip("mlflow")

from mlflow import MlflowClient

from src import model_registry
from src.evaluate_final import FINAL_THRESHOLD
from src.track_experiment import tracking_uri


def assessment(run, *, family="xgboost", ap=0.76, detected=38, false_alarms=14):
    return {
        "run_id": run.info.run_id,
        "source": f"{run.info.artifact_uri.rstrip('/')}/model",
        "manifest_sha256": "a" * 64,
        "model_family": family,
        "decision_threshold": FINAL_THRESHOLD,
        "metrics": {"average_precision": ap, "true_positives": detected, "false_positives": false_alarms},
    }


@pytest.fixture
def registry(tmp_path, monkeypatch):
    client = MlflowClient(tracking_uri=tracking_uri(tmp_path))
    experiment = client.create_experiment("registry-test", artifact_location=(tmp_path / "artifacts").as_uri())
    baseline, weak, equal = [client.create_run(experiment) for _ in range(3)]
    assessments = {
        baseline.info.run_id: assessment(baseline),
        weak.info.run_id: assessment(weak, family="logistic-regression", ap=0.38, detected=21, false_alarms=20),
        equal.info.run_id: assessment(equal),
    }
    monkeypatch.setattr(model_registry, "assess_run", lambda _client, run_id, _dataset: assessments[run_id])
    return model_registry.ModelRegistry(client, Path("unused.csv")), assessments


def test_registry_rejection_promotion_and_rollback(registry):
    registry, assessments = registry
    baseline, weak, equal = assessments.keys()
    initial = registry.register(baseline)["version"]
    assert registry.register(baseline) == {
        "model": model_registry.MODEL_NAME, "version": initial, "run_id": baseline, "reused": True,
    }
    assert registry.bootstrap(initial)["champion"] == initial
    weak_version = registry.register(weak)["version"]
    rejection = registry.promote(weak_version)
    assert rejection["decision"] == "rejected" and len(rejection["reasons"]) == 2
    assert registry.champion_version() == initial
    evidence = json.loads(Path(registry.client.download_artifacts(weak, rejection["evidence"])).read_text(encoding="utf-8"))
    assert evidence["decision"] == "rejected" and evidence["compared_with"] == initial

    equal_version = registry.register(equal)["version"]
    assert registry.promote(equal_version)["champion"] == equal_version
    assert registry.promote(equal_version)["decision"] == "already_champion"
    assert registry.rollback()["champion"] == initial
    assert registry.status()["champion"] == initial
    assert len(registry.status()["versions"]) == 3


def test_promotion_requires_verified_registry_identity(registry):
    registry, assessments = registry
    baseline, _, equal = assessments.keys()
    initial = registry.register(baseline)["version"]
    candidate = registry.register(equal)["version"]
    with pytest.raises(ValueError, match="Initialize the champion"):
        registry.promote(candidate)
    registry.bootstrap(initial)
    registry.client.set_model_version_tag(model_registry.MODEL_NAME, candidate, model_registry.MANIFEST_TAG, "changed")
    with pytest.raises(ValueError, match="no longer matches"):
        registry.promote(candidate)
    assert registry.champion_version() == initial


def test_gate_requires_average_precision_detection_and_false_alarm_budget():
    champion = {"metrics": {"average_precision": 0.76, "true_positives": 38, "false_positives": 14}}
    candidate = {"metrics": {"average_precision": 0.75, "true_positives": 37, "false_positives": 21}}
    assert len(model_registry.promotion_failures(candidate, champion)) == 3
    assert model_registry.promotion_failures(champion, champion) == []
