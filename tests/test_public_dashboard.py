import json

import httpx
import pytest

pytest.importorskip("streamlit")

import streamlit as st

from src.access_keys import KEY_HEADER
from src.api.schemas import GUEST_BATCH_ROWS
from src.dashboard import access, client
from src.dashboard.batch import SAMPLE
from tests.test_dashboard import READ_ROUTES, READINGS, analysis_body, open_dashboard, record, select_row, submit


OWNER = {"is_logged_in": True, "email": "Owner@example.com", "email_verified": True}


class User(dict):
    def to_dict(self):
        return dict(self)


@pytest.fixture
def public(monkeypatch, tmp_path):
    """Publish the dashboard with separate keys and one listed owner."""
    monkeypatch.setenv("MACHINEGUARD_PUBLIC_DOMAIN", "demo.example.com")
    for name, variable in (("operator", "MACHINEGUARD_API_KEY_FILE"), ("guest", "MACHINEGUARD_GUEST_KEY_FILE")):
        (tmp_path / name).write_text(f"mg_{name}_{'x' * 24}\n")
        monkeypatch.setenv(variable, str(tmp_path / name))
    sections = {"auth": {"client_id": "example"}, "owner": {"emails": ["owner@example.com"]}}
    monkeypatch.setattr(access, "_secrets", lambda section: sections.get(section, {}))
    monkeypatch.setattr(access, "visitor_limiter", lambda limiter=access.VisitorLimiter(): limiter)

    def sign_in(**user):
        monkeypatch.setattr(st, "user", User(user))

    sign_in()
    return sign_in


def handler(requests):
    def respond(request):
        requests.append(request)
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ready", "model_run_id": "example-run", "model_version": "3"})
        if path == "/analyze":
            return httpx.Response(200, json=analysis_body())
        if path == "/predictions":
            return httpx.Response(200, json={"total": 1, "limit": 20, "offset": 0, "items": [record()]})
        if path == "/feedback/quality":
            return httpx.Response(200, json=READ_ROUTES[path])
        if path.startswith("/predictions/"):
            return httpx.Response(200, json={**record(), "explanation": None, "explanation_error": "Unavailable."})
        return httpx.Response(503, json={"detail": "Not part of this test."})
    return respond


def texts(app):
    return " ".join(item.value for kind in (app.caption, app.info, app.markdown) for item in kind)


@pytest.mark.parametrize(("user", "owner"), [
    ({}, False),
    (OWNER, True),
    ({**OWNER, "email": "visitor@example.com"}, False),
    ({**OWNER, "email_verified": False}, False),
    ({**OWNER, "email_verified": "true"}, False),
    ({"email": "owner@example.com", "email_verified": True}, False),
    ({"is_logged_in": True, "email_verified": True}, False),
])
def test_only_a_verified_listed_address_can_write(public, user, owner):
    public(**user)
    assert access.is_owner() is owner and access.can_write() is owner


@pytest.mark.parametrize("section", [{}, {"emails": []}, {"emails": ""}, {"emails": "owner@example.com"}])
def test_a_missing_or_misspelled_owner_list_gives_nobody_access(public, monkeypatch, section):
    public(**OWNER)
    monkeypatch.setattr(access, "_secrets", lambda _name: section)
    assert not access.can_write()


def test_a_private_dashboard_is_unchanged(public, monkeypatch):
    monkeypatch.delenv("MACHINEGUARD_PUBLIC_DOMAIN")
    assert access.can_write()
    with client.create_client() as connection:
        assert "operator" in connection.headers[KEY_HEADER]
        assert connection.event_hooks["request"] == []


def test_guests_never_use_the_dashboard_key(public, monkeypatch):
    with client.create_client() as connection:
        assert "guest" in connection.headers[KEY_HEADER]
    public(**OWNER)
    with client.create_client() as connection:
        assert "operator" in connection.headers[KEY_HEADER]
    public()
    monkeypatch.delenv("MACHINEGUARD_GUEST_KEY_FILE")
    with pytest.raises(client.DashboardAPIError, match="could not be read"):
        client.create_client()


def test_each_visitor_has_a_separate_allowance(public, monkeypatch):
    addresses = {"value": "192.0.2.1"}
    monkeypatch.setattr(access, "visitor_address", lambda: addresses["value"])

    def connect():
        connection = client.create_client()
        connection._transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=[]))
        connection._mounts = {}
        return connection

    first = connect()
    batches = access.VISITOR_REQUESTS_PER_MINUTE // 10
    for _ in range(batches):
        first.post("/analyze/batch", json={})
    with pytest.raises(client.DashboardAPIError, match="many requests"):
        client.machine_status(first)
    assert first.get("/health").status_code == 200
    addresses["value"] = "192.0.2.2"
    assert client.machine_status(connect()) == []


@pytest.mark.parametrize(("forwarded", "address"), [
    ("198.51.100.7", "198.51.100.7"), ("203.0.113.9, 198.51.100.7", "198.51.100.7"),
    ("2001:db8:1:2:3::4", "2001:db8:1:2::/64"), (None, "unknown"),
])
def test_the_visitor_address_comes_from_the_nearest_proxy(monkeypatch, forwarded, address):
    context = type("Context", (), {"headers": {"X-Forwarded-For": forwarded} if forwarded else {}})
    monkeypatch.setattr(st, "context", context)
    assert access.visitor_address() == address


def test_a_guest_analyzes_without_saving(public, monkeypatch):
    requests = []
    app = open_dashboard(monkeypatch, handler(requests))
    assert "Guest mode" in texts(app) and any(button.label == "Owner sign in" for button in app.button)
    submit(app)
    sent = next(request for request in requests if request.url.path == "/analyze")
    assert sent.url.params["save"] == "false" and json.loads(sent.content) == READINGS

    public(**OWNER)
    app.run()
    assert "Signed in as the owner" in texts(app) and any(button.label == "Sign out" for button in app.button)
    submit(app)
    assert [request for request in requests if request.url.path == "/analyze"][-1].url.params["save"] == "true"


def test_a_guest_cannot_save_a_file_and_has_a_smaller_limit(public, monkeypatch):
    app = open_dashboard(monkeypatch, handler([]), "batch")
    assert not app.checkbox and "Guest results are not saved" in texts(app)
    header, row = SAMPLE.splitlines()[:2]
    app.file_uploader[0].upload("large.csv", "\n".join([header, *[row] * (GUEST_BATCH_ROWS + 1)]).encode(), "text/csv").run()
    assert not app.exception and f"up to {GUEST_BATCH_ROWS} rows" in app.error[0].value


def test_the_page_explains_a_stopped_simulator_to_guests(public, monkeypatch):
    def respond(request):
        return httpx.Response(200, json=[]) if request.url.path == "/machines" else handler([])(request)

    app = open_dashboard(monkeypatch, respond, "machines")
    assert "not running right now" in texts(app) and not app.code


def test_only_the_owner_sees_the_outcome_form(public, monkeypatch):
    app = open_dashboard(monkeypatch, handler([]), "history")
    select_row(app, "history")
    assert "Only the owner of this demo" in texts(app)
    assert not any(button.label == "Save feedback" for button in app.button)

    public(**OWNER)
    app = open_dashboard(monkeypatch, handler([]), "history")
    select_row(app, "history")
    assert any(button.label == "Save feedback" for button in app.button)
