import json

import pytest

pytest.importorskip("mlflow")

from mlflow import MlflowClient

from src import approve_feedback as approval
from src.model_registry import MODEL_NAME
from src.track_experiment import tracking_uri
from src.train_feedback import MODEL_NAMES


@pytest.fixture
def governance(tmp_path, monkeypatch):
    store = tmp_path / "tracking"
    store.mkdir()
    client = MlflowClient(tracking_uri=tracking_uri(store))
    experiment = client.create_experiment("candidate fixtures", artifact_location=(store / "artifacts").as_uri())
    for source, model in MODEL_NAMES.items():
        client.create_registered_model(model)
        for _ in range(2):
            run = client.create_run(experiment)
            client.set_terminated(run.info.run_id, "FINISHED")
            client.create_model_version(model, run.info.artifact_uri + "/model", run_id=run.info.run_id)
    client.create_registered_model(MODEL_NAME)
    model = client.create_model_version(MODEL_NAME, run.info.artifact_uri + "/model", run_id=run.info.run_id)
    client.set_registered_model_alias(MODEL_NAME, "champion", model.version)
    monkeypatch.setattr(approval, "source_tags", lambda _: {"mlflow.source.git.commit": "a" * 40, "source.git_dirty": "false"})

    proofs = {"first": ("1", "eligible_for_review"), "second": ("2", "eligible_for_review"),
              "weak": ("2", "rejected")}

    def verify(_, source, shadow_run_id, *args):
        version, decision = proofs[shadow_run_id]
        return {"shadow_run_id": shadow_run_id, "shadow_sha256": "b" * 64, "feedback_source": source,
                "decision": decision, "evaluation_snapshot_id": "c" * 64,
                "champion": {"model_version": "1", "run_id": "d" * 32},
                "challenger": {"version": version, "registry_model": MODEL_NAMES[source], "run_id": "e" * 32}}
    monkeypatch.setattr(approval, "verify_shadow_evidence", verify)

    def execute(action, request, shadow=None, *, source="demo", reason="Reviewed evidence"):
        return approval.execute_decision(store, tmp_path / "snapshots", tmp_path / "benchmark.csv", tmp_path,
                                         source, action, request, "operator", reason, shadow)

    def status(stage=False, source="demo"):
        return approval.approval_status(store, source, tmp_path / "snapshots", tmp_path / "benchmark.csv", stage=stage)
    return client, execute, status, proofs


def test_approval_rejection_staging_rollback_and_revocation(governance):
    client, execute, status, _ = governance
    with pytest.raises(ValueError, match="quality gate"):
        execute("approve", "weak-approval", "weak")
    rejected = execute("reject", "reject-weak", "weak")
    assert rejected["after"] is None and rejected["proof"]["decision"] == "rejected"
    first = execute("approve", "first-approval", "first")
    assert first["after"]["approval_run_id"] == first["run_id"]
    assert execute("approve", "first-approval", "first") == first
    with pytest.raises(ValueError, match="new request ID"):
        execute("approve", "first-approval", "first", reason="Different reason")
    assert status(stage=True)["staging_status"] == "ready_for_staging"
    assert status(source="observed")["selection"] is None
    second = execute("approve", "second-approval", "second")
    assert status()["alias_version"] == "2"
    rollback = execute("rollback", "restore-first")
    assert rollback["after"] == first["after"] and rollback["before"] == second["after"]
    assert status(stage=True)["alias_version"] == "1"
    revoked = execute("revoke", "withdraw-first")
    assert revoked["after"] is None and status()["alias_version"] is None
    with pytest.raises(ValueError, match="completed approved selection"):
        status(stage=True)
    assert str(client.get_model_version_by_alias(MODEL_NAME, "champion").version) == "1"
    assert len(status()["decisions"]) == 5
    with open(client.download_artifacts(rollback["run_id"], "evidence/approval-decision.json"), encoding="utf-8") as file:
        assert json.load(file) == rollback
    execute("approve", "observed-approval", "first", source="observed")
    assert status(stage=True, source="observed")["alias_version"] == "1"
    assert status()["alias_version"] is None


@pytest.mark.parametrize("after_alias_change", [False, True])
def test_pending_operation_is_recoverable_and_blocks_staging(governance, monkeypatch, after_alias_change):
    client, execute, status, _ = governance
    original = MlflowClient.set_registered_model_alias

    def interrupt(self, name, alias, version):
        if after_alias_change:
            original(self, name, alias, version)
        raise OSError("Simulated alias update interruption")

    with monkeypatch.context() as patch:
        patch.setattr(MlflowClient, "set_registered_model_alias", interrupt)
        with pytest.raises(OSError, match="interruption"):
            execute("approve", "pending", "first")
    assert status()["pending_request"] == "pending"
    with pytest.raises(ValueError, match="pending approval request"):
        execute("approve", "other", "second")
    with pytest.raises(ValueError, match="completed approved selection"):
        status(stage=True)
    recovered = execute("approve", "pending", "first")
    assert len(status()["decisions"]) == 1
    assert status(stage=True)["alias_version"] == "1"
    assert client.get_run(recovered["run_id"]).data.tags[approval.STATUS_TAG] == "applied"


def test_stale_proof_and_external_alias_drift_block_staging(governance):
    client, execute, status, proofs = governance
    event = execute("approve", "first", "first")
    proofs["first"] = ("1", "rejected")
    with pytest.raises(ValueError, match="no longer has matching eligible"):
        status(stage=True)
    proofs["first"] = ("1", "eligible_for_review")
    client.set_registered_model_alias(MODEL_NAMES["demo"], approval.APPROVED_ALIAS, "2")
    assert status()["alias_consistent"] is False
    with pytest.raises(ValueError, match="differs from the applied approval journal"):
        status(stage=True)
    client.set_registered_model_alias(MODEL_NAMES["demo"], approval.APPROVED_ALIAS, "1")
    client.log_dict(event["run_id"], {**event, "reason": "changed"}, "evidence/approval-decision.json")
    with pytest.raises(ValueError, match="checksum"):
        status()


def test_pending_stale_approval_aborts_without_alias_mutation(governance, monkeypatch):
    _, execute, status, proofs = governance
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise OSError("Simulated interruption")
        patch.setattr(MlflowClient, "set_registered_model_alias", interrupt)
        with pytest.raises(OSError, match="interruption"):
            execute("approve", "stale-pending", "first")
    proofs["first"] = ("1", "rejected")
    with pytest.raises(ValueError, match="no longer has matching eligible"):
        execute("approve", "stale-pending", "first")
    assert status()["pending_request"] is None and status()["alias_version"] is None
    with pytest.raises(ValueError, match="request was aborted"):
        execute("approve", "stale-pending", "first")
    proofs["first"] = ("1", "eligible_for_review")
    execute("approve", "fresh-request", "first")
    assert status(stage=True)["alias_version"] == "1"
