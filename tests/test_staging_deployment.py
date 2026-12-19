import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

@pytest.fixture
def run_staging(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "docker"))
    import run_staging
    return run_staging


def release(version):
    return {"image": "registry.example/model@sha256:" + "a" * 64, "revision": "b" * 40, "source": "demo",
            "selection": {"approval_run_id": f"approval-{version}"}, "identity": {"model_version": version}}


def test_probe_checks_model_identity_and_score(run_staging):
    identity = {"model_run_id": "run", "approval_run_id": "approval", "model_version": "1"}
    expected = {"failure_probability": 0.4, "decision_threshold": 0.5, "alert": False}
    prepared = {"identity": identity, "expected": expected}
    actual = {"health": {**identity, "status": "ready"}, "prediction": {**identity, **expected}}
    run_staging.check_response(prepared, actual)
    with pytest.raises(ValueError, match="identities"):
        run_staging.check_response(prepared, {**actual, "health": {**identity, "status": "ready", "model_version": "2"}})
    with pytest.raises(ValueError, match="prediction differs"):
        run_staging.check_response(prepared, {**actual, "prediction": {**actual["prediction"], "alert": True}})


def test_staging_history_rolls_back_only_to_recorded_release(tmp_path, monkeypatch, run_staging):
    history = tmp_path / "staging.db"
    first, second = release("1"), release("2")
    requested = [first, second]
    calls = []

    def launch(compose, image, source, allow_demo, recorded):
        calls.append(recorded)
        return recorded or requested.pop(0)

    monkeypatch.setattr(run_staging, "launch", launch)
    assert run_staging.deploy(("docker", "compose"), history, first["image"], "demo", True, rollback=False) == first
    assert run_staging.deploy(("docker", "compose"), history, second["image"], "demo", True, rollback=False) == second
    assert run_staging.deploy(("docker", "compose"), history, None, None, True, rollback=True) == first
    assert calls[-1] == first
    with closing(sqlite3.connect(history)) as connection:
        assert run_staging.read_history(connection) == (first, second)


@pytest.mark.parametrize("can_restore", [False, True])
def test_unhealthy_rollout_preserves_history_and_recovers_only_valid_previous(tmp_path, monkeypatch, can_restore, run_staging):
    history = tmp_path / "staging.db"
    first = release("1")
    with closing(sqlite3.connect(history)) as connection, connection:
        run_staging.read_history(connection)
        run_staging.write_history(connection, first, None, None)
    stopped = []

    def launch(compose, image, source, allow_demo, recorded):
        if recorded:
            if can_restore:
                return recorded
            raise ValueError("Approval revoked")
        raise run_staging.DeploymentError("Unhealthy candidate")

    monkeypatch.setattr(run_staging, "launch", launch)
    monkeypatch.setattr(run_staging.subprocess, "run", lambda args, **kwargs: stopped.append(args))
    expected = "restored the previous" if can_restore else "staging was stopped"
    with pytest.raises(ValueError, match=expected):
        run_staging.deploy(("docker", "compose"), history, first["image"], "demo", True, rollback=False)
    with closing(sqlite3.connect(history)) as connection:
        assert run_staging.read_history(connection) == (first, None)
    assert stopped == ([] if can_restore else [("docker", "compose", "--profile", "staging", "stop", "staging-api")])
