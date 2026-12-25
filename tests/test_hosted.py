import os
import re
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

import streamlit as st

from src import hosted
from src.access_keys import CLIENT_KEY_FILE, GUEST_KEY_FILE, KEYS_FILE, read_keys
from src.dashboard import access


ROOT = Path(__file__).resolve().parents[1]


class Process:
    def __init__(self, command, cwd=None, env=None):
        self.command, self.environment, self.code = command, env, None

    def poll(self):
        return self.code

    def terminate(self):
        self.code = 0

    def wait(self, timeout=None):
        return self.code


@pytest.fixture
def host(monkeypatch):
    """Record the started processes and let the test choose the source revision."""
    started, prepared, state = [], [], {"revision": "a" * 40}
    monkeypatch.setenv(CLIENT_KEY_FILE, "/private/operator")
    for name in ("MACHINEGUARD_API_URL", GUEST_KEY_FILE, access.PUBLIC_DOMAIN, access.SESSION_LIMIT):
        # Setting a value first makes monkeypatch remove what the demo writes.
        monkeypatch.setenv(name, "")

    def start(*args, **kwargs):
        started.append(Process(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(hosted.subprocess, "Popen", start)
    monkeypatch.setattr(hosted.subprocess, "run", lambda *args, **kwargs: prepared.append(kwargs))
    monkeypatch.setattr(hosted, "source_revision", lambda repository: state["revision"])
    monkeypatch.setattr(hosted.HostedDemo, "_wait_for_api", lambda self, url: None)
    demo = hosted.HostedDemo(ROOT)
    yield demo, started, prepared, state
    demo.stop()


def test_the_dashboard_receives_only_a_guest_key(host):
    demo, started, prepared, _ = host
    demo.ensure()
    api, simulator = started
    assert "src.api.app:app" in api.command and api.command[api.command.index("--host") + 1] == "127.0.0.1"
    assert {key.name: key.role for key in read_keys(Path(api.environment[KEYS_FILE]))} == {"guest": "guest", "simulator": "operator"}
    assert "src.simulator" in simulator.command and simulator.environment[CLIENT_KEY_FILE].endswith("/simulator")
    assert CLIENT_KEY_FILE not in os.environ and os.environ[GUEST_KEY_FILE].endswith("/guest")
    assert access.is_public()
    # The checkout stays unchanged, because the host restarts the app when its files change.
    assert ROOT not in demo.state.parents and prepared[0]["env"]["MACHINEGUARD_STATE"] == str(demo.state)


def test_the_demo_restarts_only_after_an_update_or_a_stopped_process(host):
    demo, started, _, state = host
    demo.ensure()
    demo.ensure()
    assert len(started) == 2
    first = demo.state
    state["revision"] = "b" * 40
    demo.ensure()
    assert len(started) == 4 and started[0].poll() == 0 and not first.exists()
    started[-1].code = 1
    demo.ensure()
    assert len(started) == 6 and all(item.poll() is None for item in demo.processes)


def test_a_failed_start_is_not_repeated_for_every_visitor(host, monkeypatch, capsys):
    demo, started, prepared, _ = host
    attempts, clock = [], [100.0]

    def fail(*args, **kwargs):
        attempts.append(args)
        raise subprocess.CalledProcessError(1, "prepare")

    monkeypatch.setattr(hosted, "monotonic", lambda: clock[0])
    monkeypatch.setattr(hosted.subprocess, "run", fail)
    for _ in range(2):
        with pytest.raises(hosted.DemoError):
            demo.ensure()
    assert len(attempts) == 1 and demo.state is None and not started
    assert "could not start" in capsys.readouterr().err
    clock[0] += hosted.RETRY_SECONDS
    monkeypatch.setattr(hosted.subprocess, "run", lambda *args, **kwargs: None)
    demo.ensure()
    assert len(started) == 2


def test_hosted_visitors_are_limited_by_session(monkeypatch):
    monkeypatch.setenv(access.SESSION_LIMIT, "1")
    monkeypatch.setattr(st, "session_state", {})
    visitor = access.visitor_address()
    assert visitor.startswith("session ") and access.visitor_address() == visitor
    monkeypatch.setattr(st, "session_state", {})
    assert access.visitor_address() != visitor


def test_every_hosted_package_is_pinned():
    lines = (ROOT / "src" / "dashboard" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    files = [ROOT / "src" / "dashboard" / line.split()[1] for line in lines if line.startswith(("-r", "-c"))]
    pinned = {name for file in files for name in re.findall(r"^([a-z0-9-]+)(?:\[[a-z,]+\])?==", file.read_text(encoding="utf-8"), re.MULTILINE)}
    assert len(files) == 3 and {line for line in lines if re.match(r"[a-z]", line)} <= pinned
