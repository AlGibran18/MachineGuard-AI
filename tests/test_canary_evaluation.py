import json

import pytest

pytest.importorskip("mlflow")

from mlflow import MlflowClient

from src import evaluate_canary, verify_canary_rollout
from src.api.canary import CanaryConfig, assigned_route
from src.api.schemas import FeedbackRequest, PredictionRequest
from src.monitoring.canary_feedback import CanaryFeedbackStore
from src.track_experiment import tracking_uri


def configuration():
    return CanaryConfig(percentage=50, allow_demo=True,
                        champion={"model_run_id": "a" * 32, "model_version": "2", "decision_threshold": 0.5},
                        challenger={"model_run_id": "b" * 32, "model_version": "1", "decision_threshold": 0.5,
                                    "registry_model": "machineguard-feedback-demo-candidate", "model_source": "demo",
                                    "approval_run_id": "c" * 32, "deployment_id": "d" * 64})


def record_group(store, rollout, config, route, count=24, *, weak=False, labeled=True):
    ids = []
    candidates = (f"{route}-{index}" for index in range(1000) if assigned_route(f"{route}-{index}", 50) == route)
    for index in range(count):
        request_id = next(candidates)
        label = index % 2
        payload = PredictionRequest(machine_type="L", air_temperature_k=335.0, process_temperature_k=345.0,
                                    rotational_speed_rpm=1500, torque_nm=float(index + (100 if route == "challenger" else 0)),
                                    tool_wear_min=5)
        event_id = store.begin(rollout, request_id, route, payload)
        probability = 0.9 if (label == 1) != weak else 0.1
        result = {**getattr(config, route).model_dump(), "request_id": request_id, "canary_event_id": event_id,
                  "rollout_id": rollout, "assigned_route": route, "served_route": route,
                  "model_source": "benchmark" if route == "champion" else "demo",
                  "failure_probability": probability, "alert": probability >= 0.5}
        store.finish(event_id, 15.0, prediction=result)
        if labeled:
            store.label(event_id, FeedbackRequest(actual_failure=label, feedback_source="demo"))
        ids.append(event_id)
    return ids


@pytest.fixture
def rollout(tmp_path):
    store = CanaryFeedbackStore(tmp_path / "journal.sqlite3")
    store.initialize()
    config = configuration()
    rollout_id = store.open_rollout(config.model_dump())
    return store, config, rollout_id


def test_rollout_gate_advance_and_evidence(rollout, tmp_path, monkeypatch):
    store, config, rollout_id = rollout
    for route in ("champion", "challenger"):
        record_group(store, rollout_id, config, route)
    _, events = store.snapshot(rollout_id)
    report = evaluate_canary.evaluate_events(config, events, set(), approval_valid=True)
    assert report["decision"] == "advance_rollout_review"
    assert report["counts"]["attempts"] == 48
    assert report["groups"]["challenger"]["metrics"]["average_precision"] == 1.0
    tracking = tmp_path / "tracking"
    monkeypatch.setattr(evaluate_canary, "source_tags", lambda _: {"mlflow.source.git.commit": "a" * 40, "source.git_dirty": "false"})
    monkeypatch.setattr(evaluate_canary, "rollout_lineage", lambda *_: ({"approval_run_id": "c" * 32}, set(), True, {}))
    monkeypatch.setattr(evaluate_canary, "verify_live_approval", lambda *_: None)
    with pytest.raises(ValueError, match="allow-demo"):
        evaluate_canary.evaluate_rollout(store.path, rollout_id, tracking, tmp_path, tmp_path, tmp_path, allow_demo=False)
    saved = evaluate_canary.evaluate_rollout(store.path, rollout_id, tracking, tmp_path, tmp_path, tmp_path, allow_demo=True)
    assert saved["decision"] == "advance_rollout_review" and len(saved["snapshot_sha256"]) == 64
    client = MlflowClient(tracking_uri=tracking_uri(tracking))
    run = client.get_run(saved["run_id"])
    assert run.info.status == "FINISHED" and run.data.metrics["challenger_qualified_labeled"] == 24
    with open(client.download_artifacts(saved["run_id"], "evidence/canary-rollout-review.json"), encoding="utf-8") as file:
        assert json.load(file) == saved
    def verify(*, replay=True, run_id=saved["run_id"], selected=config, previous=None):
        return verify_canary_rollout.verify_review(store.path, run_id, rollout_id, selected, tracking,
                                                  tmp_path, tmp_path, tmp_path, replay=replay,
                                                  previous_rollout_id=previous)
    assert verify()["snapshot_sha256"] == saved["snapshot_sha256"]
    with pytest.raises(ValueError, match="configuration"):
        verify(selected=config.model_copy(update={"percentage": 25}))
    with monkeypatch.context() as expired:
        expired.setattr(verify_canary_rollout, "time", lambda: run.info.end_time / 1000 + 86401)
        with pytest.raises(ValueError, match="24 hours"):
            verify()
    prior = store.open_rollout(config.model_copy(update={"percentage": 10}).model_dump())
    store.begin(prior, events[0]["request_id"], "champion",
                PredictionRequest(machine_type="L", air_temperature_k=338.0, process_temperature_k=348.0,
                                  rotational_speed_rpm=1500, torque_nm=10.0, tool_wear_min=5))
    with pytest.raises(ValueError, match="independent requests"):
        verify(previous=prior)
    def stale(*args):
        raise ValueError("Approval revoked during the evaluation")
    monkeypatch.setattr(evaluate_canary, "verify_live_approval", stale)
    revoked = evaluate_canary.evaluate_rollout(store.path, rollout_id, tracking, tmp_path, tmp_path, tmp_path, allow_demo=True)
    assert revoked["decision"] == "rollback_review" and not revoked["approval_valid"]
    assert revoked["snapshot_sha256"] == saved["snapshot_sha256"]
    with pytest.raises(ValueError, match="approval differs"):
        verify()
    with pytest.raises(ValueError, match="successful canary advance"):
        verify(run_id=revoked["run_id"])
    payload = PredictionRequest(machine_type="L", air_temperature_k=337.0, process_temperature_k=347.0,
                                rotational_speed_rpm=1500, torque_nm=10.0, tool_wear_min=5)
    store.begin(rollout_id, "new-after-review", "champion", payload)
    with pytest.raises(ValueError, match="outcomes changed"):
        verify(replay=False)


def test_gate_holds_insufficient_labels_and_excludes_duplicates_and_overlap(rollout):
    store, config, rollout_id = rollout
    record_group(store, rollout_id, config, "champion")
    record_group(store, rollout_id, config, "challenger", labeled=False)
    _, events = store.snapshot(rollout_id)
    report = evaluate_canary.evaluate_events(config, events, set(), approval_valid=True)
    assert report["decision"] == "hold" and report["groups"]["challenger"]["qualified_labeled"] == 0
    # Duplicate a predictor group and request identity within the immutable evaluation cohort.
    events[1]["predictor_sha256"] = events[0]["predictor_sha256"]
    seen = {events[2]["predictor_sha256"]}
    report = evaluate_canary.evaluate_events(config, events, seen, approval_valid=True)
    assert report["counts"]["duplicate_events"] == 2 and report["counts"]["overlap_events"] == 1
    assert report["groups"]["champion"]["qualified_labeled"] == 21


def test_gate_rejects_weak_challenger_and_stale_approval(rollout):
    store, config, rollout_id = rollout
    record_group(store, rollout_id, config, "champion")
    record_group(store, rollout_id, config, "challenger", weak=True)
    _, events = store.snapshot(rollout_id)
    report = evaluate_canary.evaluate_events(config, events, set(), approval_valid=True)
    assert report["decision"] == "rollback_review"
    assert any("underperforms" in reason for reason in report["reasons"])
    report = evaluate_canary.evaluate_events(config, [], set(), approval_valid=False)
    assert report["decision"] == "rollback_review" and not report["approval_valid"]


def test_pending_failed_fallback_and_identity_drift_are_visible(rollout):
    store, config, rollout_id = rollout
    record_group(store, rollout_id, config, "champion")
    record_group(store, rollout_id, config, "challenger")
    _, events = store.snapshot(rollout_id)
    pending = {**events[0], "status": "pending", "prediction": None, "actual_failure": None}
    assert evaluate_canary.evaluate_events(config, [*events, pending], set(), approval_valid=True)["decision"] == "hold"
    failed = {**pending, "status": "failed", "error": "backend_unavailable"}
    assert evaluate_canary.evaluate_events(config, [*events, failed], set(), approval_valid=True)["decision"] == "rollback_review"
    challenger = next(event for event in events if event["assigned_route"] == "challenger")
    challenger["prediction"].update({**config.champion.model_dump(), "served_route": "champion", "model_source": "benchmark",
                                     "fallback_reason": "challenger_unavailable"})
    report = evaluate_canary.evaluate_events(config, events, set(), approval_valid=True)
    assert report["decision"] == "rollback_review" and report["counts"]["fallback"] == 1
