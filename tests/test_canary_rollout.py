from pathlib import Path

import pytest


@pytest.fixture
def controller(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "docker"))
    import run_canary
    return run_canary, run_canary.RolloutJournal(tmp_path / "rollout.db")


def request(action, percentage, review=None):
    return {"action": action, "percentage": percentage, "source": "demo", "allow_demo": True,
            "review_run_id": review, "reviewer": "test-reviewer", "reason": "Test traffic change"}


def health(percentage, rollout):
    return {"status": "ready", "configured_percentage": percentage, "challenger_enabled": bool(percentage),
            "disabled_reason": None, "rollout_id": rollout, "champion": {"model_run_id": "a", "model_version": "1"},
            "challenger": {"model_run_id": "b"}}


@pytest.fixture
def runtime(controller, monkeypatch):
    module, journal = controller
    live = {"health": None, "stopped": False, "calls": [], "replay_error": False}

    def prepare(compose, recorded, source, percentage, demo):
        return compose, {}, {"percentage": percentage, "champion": {"model_run_id": "a", "model_version": "1"},
                             "challenger": {"model_run_id": "b"}}

    def launch(compose, env, config):
        percentage = config["percentage"]
        live["calls"].append(("launch", percentage))
        live["health"] = health(percentage, f'{len(live["calls"]):032x}')
        live["stopped"] = False
        return live["health"]

    def stop(*args):
        live["calls"].append(("stop",))
        live["stopped"] = True

    def verify(compose, env, config, rollout, review, previous, *, replay):
        live["calls"].append(("review", config["percentage"], replay, previous))
        assert live["stopped"] == replay
        if replay and live["replay_error"]:
            raise ValueError("Stale review")
        return {"rollout_id": rollout, "run_id": review}

    monkeypatch.setattr(module, "prepare_config", prepare)
    monkeypatch.setattr(module, "launch_config", launch)
    monkeypatch.setattr(module, "gateway_health", lambda *args: live["health"])
    monkeypatch.setattr(module, "stop_gateway", stop)
    monkeypatch.setattr(module, "verify_evidence", verify)
    monkeypatch.setattr(module, "champion_only", lambda *args: launch((), {}, {"percentage": 0}))
    return module, journal, live


def change(runtime, request_id, action, percentage, review=None):
    module, journal, _ = runtime
    return module.change_traffic((), {"source": "demo"}, journal, request_id, request(action, percentage, review))


def test_progressive_rollout_and_idempotent_retry(runtime):
    _, journal, live = runtime
    first = change(runtime, "start", "start", 10)
    with pytest.raises(ValueError, match="one managed traffic step"):
        change(runtime, "skip", "advance", 50, "one")
    assert live["health"] == first["health"]
    second = change(runtime, "next", "advance", 25, "one")
    assert second["health"]["configured_percentage"] == 25
    assert second["health"]["rollout_id"] != first["health"]["rollout_id"]
    calls = list(live["calls"])
    assert change(runtime, "next", "advance", 25, "one") == second
    assert live["calls"] == calls
    with pytest.raises(ValueError, match="different traffic change"):
        change(runtime, "next", "advance", 50, "two")
    third = change(runtime, "final", "advance", 50, "two")
    assert third["health"]["configured_percentage"] == 50
    assert ("review", 25, True, first["health"]["rollout_id"]) in live["calls"]
    result = change(runtime, "rollback", "rollback", 0)
    assert result["health"]["configured_percentage"] == 0
    assert [row["state"] for row in journal.history()] == ["applied", "applied", "applied", "rejected", "applied"]


def test_failed_replay_restores_champion_only(runtime):
    _, journal, live = runtime
    change(runtime, "start", "start", 10)
    live["replay_error"] = True
    with pytest.raises(ValueError, match="rolled_back"):
        change(runtime, "advance", "advance", 25, "one")
    assert live["health"]["configured_percentage"] == 0
    assert ("launch", 25) not in live["calls"]
    entry = journal.history()[0]
    assert entry["state"] == "rolled_back"
    assert entry["result"]["evidence"]["run_id"] == "one"


def test_interrupted_change_requires_explicit_rollback(runtime):
    _, journal, live = runtime
    change(runtime, "start", "start", 10)
    journal.begin("interrupted", request("advance", 25, "one"))
    with pytest.raises(ValueError, match="interrupted traffic change"):
        change(runtime, "blocked", "start", 10)
    change(runtime, "recover", "rollback", 0)
    assert live["health"]["configured_percentage"] == 0
    assert journal.history()[1]["state"] == "interrupted"
    assert change(runtime, "restart", "start", 10)["health"]["configured_percentage"] == 10


def test_unmanaged_gateway_cannot_advance(runtime):
    _, journal, live = runtime
    change(runtime, "start", "start", 10)
    live["health"] = health(10, "f" * 32)
    with pytest.raises(ValueError, match="one managed traffic step"):
        change(runtime, "advance", "advance", 25, "one")
    assert journal.history()[0]["state"] == "rejected"
