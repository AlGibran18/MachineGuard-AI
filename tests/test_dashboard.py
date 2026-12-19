import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pydantic")

import httpx
from streamlit.testing.v1 import AppTest

from src.dashboard import client


ENTRYPOINT = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"


def open_dashboard(monkeypatch, handler):
    monkeypatch.setattr(client, "create_client", lambda: httpx.Client(
        base_url="http://testserver", transport=httpx.MockTransport(handler),
    ))
    app = AppTest.from_file(str(ENTRYPOINT), default_timeout=15).run()
    assert not app.exception
    return app


def submit(app):
    app.form_submit_button[0].click().run()
    assert not app.exception


def test_submits_readings_and_displays_the_api_decision(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ready", "model_run_id": "example-run", "model_version": "3"})
        assert request.url.path == "/predict"
        assert request.method == "POST"
        assert json.loads(request.content) == {
            "machine_type": "M", "air_temperature_k": 303.4, "process_temperature_k": 311.7,
            "rotational_speed_rpm": 1353, "torque_nm": 44.1, "tool_wear_min": 192,
        }
        return httpx.Response(200, json={
            "failure_probability": 0.4, "alert": True, "decision_threshold": 0.4,
            "model_run_id": "example-run", "model_version": "3",
        })

    app = open_dashboard(monkeypatch, handler)
    assert [request.method for request in calls] == ["GET"]
    submit(app)
    assert app.warning[0].value == "Failure alert"
    assert [(metric.label, metric.value) for metric in app.metric] == [
        ("Failure score", "40.0000%"), ("Alert threshold", "40.0000%"),
    ]
    assert app.code[0].value == "example-run"
    assert "Registry model version 3" in [caption.value for caption in app.caption]


def test_rejected_reading_replaces_the_previous_result(monkeypatch):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ready", "model_run_id": "example-run"})
        if json.loads(request.content)["air_temperature_k"] == 0:
            return httpx.Response(422, json={"detail": [{"loc": ["body", "air_temperature_k"]}]})
        return httpx.Response(200, json={
            "failure_probability": 0.2, "alert": False, "decision_threshold": 0.4,
            "model_run_id": "example-run",
        })

    app = open_dashboard(monkeypatch, handler)
    submit(app)
    assert "No failure alert" in [message.value for message in app.success]
    next(widget for widget in app.number_input if widget.label == "Air temperature (K)").set_value(0.0)
    submit(app)
    assert "Air temperature" in app.error[0].value
    assert not app.metric


def test_shows_when_api_is_unavailable(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("offline", request=request)

    app = open_dashboard(monkeypatch, handler)
    assert "unavailable" in app.warning[0].value
    submit(app)
    assert "Cannot reach" in app.error[0].value
    assert not app.metric


def test_dashboard_records_feedback_from_prediction_history(monkeypatch):
    prediction_id = "a" * 32
    item = {
        "prediction_id": prediction_id, "predicted_at": "2026-01-01T00:00:00+00:00",
        "failure_probability": 0.8, "alert": True, "decision_threshold": 0.5,
        "model_run_id": "example-run", "model_version": "3",
        "readings": {"machine_type": "M", "air_temperature_k": 303.4, "process_temperature_k": 311.7,
                     "rotational_speed_rpm": 1353, "torque_nm": 44.1, "tool_wear_min": 192},
        "actual_failure": None, "feedback_source": None, "feedback_at": None,
    }
    submissions = []

    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ready", "model_run_id": "example-run", "model_version": "3"})
        if request.url.path == "/predictions":
            return httpx.Response(200, json={"total": 1, "limit": 20, "offset": 0, "items": [item]})
        if request.url.path == "/feedback/quality":
            labeled = int(item["actual_failure"] is not None)
            return httpx.Response(200, json={"total_predictions": 1, "labeled_predictions": labeled,
                                             "unlabeled_predictions": 1-labeled, "groups": []})
        assert request.url.path == f"/predictions/{prediction_id}/feedback"
        payload = json.loads(request.content)
        submissions.append(payload)
        item.update(**payload, feedback_at="2026-01-01T01:00:00+00:00")
        return httpx.Response(200, json=item)

    app = open_dashboard(monkeypatch, handler)
    next(button for button in app.button if button.label == "Load or refresh prediction history").click().run()
    assert not app.exception
    assert app.dataframe[0].value.iloc[0]["Torque (Nm)"] == 44.1
    next(widget for widget in app.selectbox if widget.label == "Actual machine condition").select(1)
    next(button for button in app.button if button.label == "Save feedback").click().run()
    assert not app.exception
    assert submissions == [{"actual_failure": 1, "feedback_source": "demo"}]
    assert "Feedback saved." in [message.value for message in app.success]
