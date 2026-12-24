import json
import os

import httpx
import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from src import access_keys
from src.access_keys import KEY_HEADER, client_headers, create_key, digest, read_keys, revoke_key
from src.api import security
from src.api.security import MAX_BODY_BYTES, AccessPolicy, RateLimiter, SecurityMiddleware, client_address
from src.dashboard import client as dashboard


@pytest.fixture
def keys_file(tmp_path):
    return tmp_path / "access" / "keys.json"


def protected_app(policy):
    app, rejected = FastAPI(), []
    app.state.security = policy
    app.state.rejected = rejected
    app.add_middleware(SecurityMiddleware, on_reject=lambda _scope, reason: rejected.append(reason))

    @app.get("/health")
    def health():
        return "ready"

    @app.api_route("/data", methods=["GET", "POST"])
    async def data(request: Request):
        return len(await request.body())

    return TestClient(app)


def test_keys_are_stored_as_digests_and_revoked(keys_file):
    key = create_key(keys_file, "reader", "viewer", 30)
    assert key not in keys_file.read_text() and digest(key.encode()) in keys_file.read_text()
    assert os.stat(keys_file).st_mode & 0o077 == 0
    with pytest.raises(ValueError, match="already exists"):
        create_key(keys_file, "reader", "operator")
    with pytest.raises(ValueError):
        create_key(keys_file, "Bad name", "viewer")
    revoke_key(keys_file, "reader")
    assert read_keys(keys_file) == []
    with pytest.raises(ValueError, match="does not exist"):
        revoke_key(keys_file, "reader")


def test_command_prints_a_key_once_or_saves_it_for_a_client(keys_file, tmp_path, monkeypatch, capsys):
    def run(*arguments):
        monkeypatch.setattr("sys.argv", ["access_keys", "--keys-file", str(keys_file), "--client-keys", str(tmp_path), *arguments])
        access_keys.main()
        return capsys.readouterr().out

    key = run("create", "reader", "--role", "viewer").strip()
    assert digest(key.encode()) == read_keys(keys_file)[0].sha256
    saved = run("create", "dashboard-2", "--role", "operator", "--client", "dashboard")
    monkeypatch.setenv("MACHINEGUARD_API_KEY_FILE", str(tmp_path / "dashboard"))
    assert client_headers()[KEY_HEADER] not in saved
    listing = run("list")
    assert "reader\tviewer\tdefault" in listing and key not in listing
    with pytest.raises(SystemExit):
        run("create", "other", "--role", "viewer", "--client", "../escape")
    assert len(read_keys(keys_file)) == 2


def test_roles_and_rejected_keys(keys_file, caplog):
    viewer, operator = create_key(keys_file, "reader", "viewer"), create_key(keys_file, "writer", "operator")
    api = protected_app(AccessPolicy(keys_file))
    assert api.get("/health").status_code == 200
    for headers in ({}, {KEY_HEADER: ""}, {KEY_HEADER: "mg_wrong"}, {KEY_HEADER: viewer + "x"}, {KEY_HEADER: digest(viewer.encode())}):
        response = api.get("/data", headers=headers)
        assert response.status_code == 401 and response.headers["WWW-Authenticate"] == "ApiKey"
    assert api.get("/data", headers={KEY_HEADER: viewer}).status_code == 200
    assert api.post("/data", headers={KEY_HEADER: viewer}).status_code == 403
    assert api.post("/data", headers={KEY_HEADER: operator}, content=b"abc").json() == 3
    assert api.app.state.rejected == ["invalid_key"] * 5 + ["forbidden"]
    assert "from key reader: forbidden" in caplog.text
    assert api.get("/a%0Ab").status_code == 401
    assert "/a\nb" not in caplog.text
    assert not any(key in caplog.text for key in (viewer, operator))


def test_a_guest_key_is_read_only_unless_the_application_opens_a_route(keys_file):
    # Staging and the canary gateway open no routes, because their analyses are always recorded.
    guest = {KEY_HEADER: create_key(keys_file, "guest", "guest")}
    api = protected_app(AccessPolicy(keys_file))
    assert api.get("/data", headers=guest).status_code == 200
    assert api.post("/data", headers=guest).status_code == api.post("/analyze", headers=guest).status_code == 403


def test_rotation_and_a_damaged_file_take_effect_without_a_restart(keys_file):
    old = {KEY_HEADER: create_key(keys_file, "old", "operator")}
    api = protected_app(AccessPolicy(keys_file))
    new = {KEY_HEADER: create_key(keys_file, "new", "operator")}
    assert api.get("/data", headers=old).status_code == api.get("/data", headers=new).status_code == 200
    revoke_key(keys_file, "old")
    assert api.get("/data", headers=old).status_code == 401 and api.get("/data", headers=new).status_code == 200
    valid = keys_file.read_text()
    for damage in (lambda: keys_file.write_text("{"), keys_file.unlink):
        damage()
        assert api.get("/data", headers=new).status_code == api.get("/data").status_code == 503
        keys_file.write_text(valid)
        assert api.get("/data", headers=new).status_code == 200


@pytest.mark.parametrize("content", [None, "", "{}", '{"keys": [{"name": "a", "role": "admin", "sha256": "' + "a" * 64 + '"}]}'])
def test_startup_rejects_an_unusable_key_file(keys_file, monkeypatch, content):
    keys_file.parent.mkdir()
    if content is not None:
        keys_file.write_text(content)
    monkeypatch.setenv("MACHINEGUARD_API_KEYS_FILE", str(keys_file))
    with pytest.raises(RuntimeError, match="Could not read the API keys"):
        AccessPolicy.from_environment()


def test_duplicate_keys_are_rejected(keys_file):
    create_key(keys_file, "reader", "viewer")
    document = json.loads(keys_file.read_text())
    keys_file.write_text(json.dumps({"keys": document["keys"] * 2}))
    with pytest.raises(ValueError, match="unique"):
        read_keys(keys_file)


@pytest.mark.parametrize("limit", ["0", "-1", "1.5", "many"])
def test_startup_rejects_an_invalid_limit(monkeypatch, limit):
    monkeypatch.setenv("MACHINEGUARD_REQUESTS_PER_MINUTE", limit)
    with pytest.raises(RuntimeError, match="whole number"):
        AccessPolicy.from_environment()


def test_rate_limit_refills_and_separates_clients(monkeypatch):
    now = [100.0]
    limiter = RateLimiter(60, clock=lambda: now[0])
    assert [limiter.wait("a", 2) for _ in range(2)] == [0, 0]
    assert limiter.wait("a", 2) == pytest.approx(30)
    assert limiter.wait("b") == 0
    now[0] += 30
    assert limiter.wait("a", 2) == 0 and limiter.wait("a", 2) > 0
    monkeypatch.setattr(security, "MAX_TRACKED_CLIENTS", 3)
    for index in range(10):
        limiter.wait(str(index))
    assert list(limiter.buckets) == ["7", "8", "9"]


def test_rate_limit_response_and_open_paths(keys_file):
    key = {KEY_HEADER: create_key(keys_file, "slow", "viewer", 1)}
    api = protected_app(AccessPolicy(keys_file, requests_per_minute=2))
    assert api.get("/data", headers=key).status_code == 200
    limited = api.get("/data", headers=key)
    assert limited.status_code == 429 and 1 <= int(limited.headers["Retry-After"]) <= 60
    assert [api.get("/data").status_code for _ in range(3)] == [401, 401, 429]
    assert all(api.get("/health").status_code == 200 for _ in range(5))


def test_ipv6_clients_share_the_limit_of_their_network():
    assert client_address({"client": ("2001:db8::1", 1)}) == client_address({"client": ("2001:db8::ffff", 1)})
    assert client_address({"client": ("10.0.0.1", 1)}) != client_address({"client": ("10.0.0.2", 1)})


def test_body_limit_with_and_without_a_declared_size():
    api = protected_app(AccessPolicy())
    half = b"x" * (MAX_BODY_BYTES // 2)
    assert api.post("/data", content=half * 2).json() == MAX_BODY_BYTES
    assert api.post("/data", content=iter([half, half])).json() == MAX_BODY_BYTES
    assert api.post("/data", content=half * 2 + b"x").status_code == 413
    assert api.post("/data", content=iter([half, half, b"x"])).status_code == 413
    assert api.app.state.rejected == ["too_large"] * 2


def test_dashboard_sends_its_key_and_explains_rejections(keys_file, tmp_path, monkeypatch):
    monkeypatch.setenv("MACHINEGUARD_API_KEY_FILE", str(tmp_path / "missing"))
    with pytest.raises(dashboard.DashboardAPIError, match="could not be read"):
        dashboard.create_client()
    key = create_key(keys_file, "dashboard", "operator")
    (tmp_path / "dashboard").write_text(key + "\n")
    monkeypatch.setenv("MACHINEGUARD_API_KEY_FILE", str(tmp_path / "dashboard"))
    with dashboard.create_client() as client:
        assert client.headers[KEY_HEADER] == key
    for status, message in ((401, "rejected the key"), (403, "rejected the key"), (429, "too many requests")):
        transport = httpx.MockTransport(lambda _request, status=status: httpx.Response(status, json={}))
        with httpx.Client(base_url="http://api", transport=transport) as client:
            for call in (lambda: dashboard.analyze(client, {}), lambda: dashboard.quality_report(client)):
                with pytest.raises(dashboard.DashboardAPIError, match=message):
                    call()
