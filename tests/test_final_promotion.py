import pytest

pytest.importorskip("mlflow")

from mlflow import MlflowClient

from src import final_promotion as final
from src.api.canary import CanaryConfig
from src.track_experiment import tracking_uri
from src.train_feedback import MODEL_NAMES


def config(version="1", source="demo"):
    return CanaryConfig(percentage=50, allow_demo=source == "demo",
                        champion={"model_run_id": "a" * 32, "model_version": "1", "decision_threshold": 0.5},
                        challenger={"model_run_id": "b" * 32, "model_version": version, "decision_threshold": 0.6,
                                    "registry_model": MODEL_NAMES[source], "model_source": source,
                                    "approval_run_id": "c" * 32, "deployment_id": "d" * 64})


def evidence(percentage):
    return {"run_id": str(percentage) * 16, "rollout_id": str(percentage) * 16, "reviewed_percentage": percentage}


def test_final_chain_binds_both_prior_cohorts(monkeypatch, tmp_path):
    previous = [evidence(10), evidence(25)]
    calls = []
    def verify(database, run_id, rollout_id, config, *args, **kwargs):
        calls.append((config.percentage, kwargs))
        return evidence(config.percentage)
    monkeypatch.setattr(final, "verify_review", verify)
    result = final.verify_final_chain(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, config(), "50" * 16,
                                     "50" * 16, previous, replay=True)
    assert result == [*previous, evidence(50)]
    assert calls[0] == (10, {"replay": False, "historical": True, "previous_rollout_id": None})
    assert calls[1][1]["previous_rollout_id"] == previous[0]["rollout_id"]
    assert calls[2] == (50, {"replay": True, "prior_rollout_ids": tuple(item["rollout_id"] for item in previous)})
    with pytest.raises(ValueError, match="complete"):
        final.verify_final_chain(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, config(), "50" * 16, "50" * 16, previous[:1], replay=True)
    wrong = {**previous[0], "run_id": "f" * 32}
    with pytest.raises(ValueError, match="differs"):
        final.verify_final_chain(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, config(), "50" * 16, "50" * 16,
                                 [wrong, previous[1]], replay=True)


def test_production_selection_binds_source_and_configuration_checksums(monkeypatch):
    base = config()
    proof = {"feedback_source": "demo", "champion": {"run_id": base.champion.model_run_id, "model_version": "1", "decision_threshold": 0.5},
             "challenger": {"run_id": base.challenger.model_run_id, "version": "1", "registry_model": MODEL_NAMES["demo"], "decision_threshold": 0.6}}
    approval = {"approval_run_id": "c" * 32, "proof": proof}
    configuration = {**base.model_dump(), "challenger": {**final.staging_identity(approval), "decision_threshold": 0.6}}
    evidence_chain = [{**evidence(p), "feedback_source": "demo",
                       "configuration_sha256": final.digest({**configuration, "percentage": p})} for p in (10, 25, 50)]
    selection = {"promotion_id": "e" * 32, "approval": approval, "configuration": configuration, "evidence": evidence_chain}
    monkeypatch.setattr(final, "verify_model_binding", lambda *args: None)
    final.check_selection(None, "demo", selection)
    altered = {**selection, "evidence": [*evidence_chain[:2], {**evidence_chain[2], "configuration_sha256": "f" * 64}]}
    with pytest.raises(ValueError, match="traffic sequence"):
        final.check_selection(None, "demo", altered)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    store = tmp_path / "tracking"
    store.mkdir()
    client = MlflowClient(tracking_uri=tracking_uri(store))
    for source, name in MODEL_NAMES.items():
        client.create_registered_model(name)
        for _ in range(2):
            client.create_model_version(name, (tmp_path / "model").as_uri())
    client.set_registered_model_alias(MODEL_NAMES["observed"], final.PRODUCTION_ALIAS, "1")
    latest = {"version": "1"}
    monkeypatch.setattr(final, "verify_final_chain", lambda *args, **kwargs: [evidence(p) for p in (10, 25, 50)])
    monkeypatch.setattr(final, "current_approval", lambda *args: {"approval_run_id": "c" * 32,
                        "proof": {"challenger": {"version": latest["version"]}}})
    monkeypatch.setattr(final, "verify_live_approval", lambda *args: None)
    monkeypatch.setattr(final, "verified_artifact", lambda *args: None)
    return store, client, latest


def promote(registry, request_id):
    store, _, latest = registry
    return final.promote(store, store, store, store, store, config(latest["version"]), "50" * 16, "50" * 16,
                         [evidence(10), evidence(25)], request_id, "reviewer", "Final evidence reviewed")


def rollback(registry, request_id):
    store, _, _ = registry
    return final.rollback(store, store, store, "demo", request_id, "reviewer", "Restore previous verified model")


def test_final_alias_promotion_idempotency_and_previous_release_rollback(registry):
    store, client, latest = registry
    first = promote(registry, "first")
    assert first["after"]["promotion_id"]
    assert final.alias_version(client, "demo") == "1"
    assert promote(registry, "first") == first
    latest["version"] = "2"
    second = promote(registry, "second")
    assert final.alias_version(client, "demo") == "2"
    assert second["before"] == first["after"]
    assert rollback(registry, "restore-first")["after"] == first["after"]
    assert final.alias_version(client, "demo") == "1"
    assert rollback(registry, "restore-benchmark")["after"] is None
    assert final.alias_version(client, "demo") is None
    assert final.alias_version(client, "observed") == "1"
    assert final.active_selection(client, store, "demo") is None


def test_interrupted_alias_change_requires_recovery(registry, monkeypatch):
    store, client, latest = registry
    first = promote(registry, "first")
    latest["version"] = "2"
    original = final.apply_alias
    def interrupt(*args):
        original(*args)
        raise ValueError("process interrupted after alias mutation")
    with monkeypatch.context() as context:
        context.setattr(final, "apply_alias", interrupt)
        with pytest.raises(ValueError, match="interrupted"):
            promote(registry, "interrupted")
    assert final.alias_version(client, "demo") == "2"
    with pytest.raises(ValueError, match="pending"):
        final.active_selection(client, store, "demo")
    assert rollback(registry, "recover")["after"] == first["after"]
    assert final.alias_version(client, "demo") == "1"
    assert final.FinalJournal(store).records("demo")[1]["state"] == "interrupted"


def test_invalid_previous_release_falls_back_to_benchmark(registry, monkeypatch):
    store, client, latest = registry
    promote(registry, "first")
    latest["version"] = "2"
    promote(registry, "second")
    def invalid(*args):
        raise ValueError("Previous artifact checksum changed")
    monkeypatch.setattr(final, "verified_artifact", invalid)
    result = rollback(registry, "rollback")
    assert result["after"] is None and "checksum" in result["fallback_reason"]
    assert final.alias_version(client, "demo") is None
