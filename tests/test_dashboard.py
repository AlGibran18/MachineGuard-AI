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


READINGS = {
    "machine_type": "M", "air_temperature_k": 303.4, "process_temperature_k": 311.7,
    "rotational_speed_rpm": 1353, "torque_nm": 44.1, "tool_wear_min": 192,
}
CONTRIBUTIONS = [
    ("torque_nm", 44.1, -1.5), ("air_temperature_k", 303.4, 1.0), ("rotational_speed_rpm", 1353, 0.5),
    ("tool_wear_min", 192, -0.25), ("machine_type", "M", 0.125), ("process_temperature_k", 311.7, 0.0),
]
EXPLANATION_ERROR = "The explanation could not be verified against the served prediction."
DETECTOR_ERROR = "The verified anomaly detector is unavailable."


def analysis_body(**prediction):
    return {
        "prediction": {
            "failure_probability": 0.4, "alert": True, "decision_threshold": 0.4,
            "model_run_id": "example-run", "model_version": "3", "prediction_id": "b" * 32, **prediction,
        },
        "explanation": {
            "method": "exact_tree_shap", "model_family": "xgboost", "base_margin": -2.0, "raw_margin": -2.125,
            "contributions": [{"feature": name, "value": value, "contribution": effect}
                              for name, value, effect in CONTRIBUTIONS],
            "encoded_contributions": {},
        },
        "anomaly": {
            "anomaly_score": 0.7, "is_anomaly": True, "anomaly_threshold": 0.625,
            "detector_model": "example-detector", "detector_version": "2", "detector_run_id": "detector-run",
            "reference_dataset_sha256": "c" * 64,
        },
    }


def serve(body, model_version="3"):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={
                "status": "ready", "model_run_id": "example-run", "model_version": model_version,
            })
        assert request.url.path == "/analyze" and request.method == "POST"
        return httpx.Response(200, json=body)
    return handler


def values(elements):
    return [element.value for element in elements]


def test_submits_readings_and_displays_every_api_result(monkeypatch):
    calls = []
    respond = serve(analysis_body())

    def handler(request):
        calls.append(request)
        return respond(request)

    app = open_dashboard(monkeypatch, handler)
    assert [request.method for request in calls] == ["GET"]
    submit(app)
    assert json.loads(calls[-1].content) == READINGS
    assert [request.url.path for request in calls].count("/analyze") == 1
    assert values(app.warning) == ["Failure alert", "Unusual readings"]
    assert [(metric.label, metric.value) for metric in app.metric] == [
        ("Failure score", "40.0000%"), ("Alert threshold", "40.0000%"),
        ("Anomaly score", "0.7000"), ("Anomaly threshold", "0.6250"),
    ]
    assert values(app.code) == ["example-run", "detector-run"]
    assert "Registry model version 3" in values(app.caption)
    assert "Anomaly detector example-detector version 2" in values(app.caption)

    table = app.dataframe[0].value
    assert table["Contribution (log-odds)"].tolist() == [effect for _, _, effect in CONTRIBUTIONS]
    assert table["Reading"].tolist() == ["44.1 Nm", "303.4 K", "1353 rpm", "192 min", "M", "311.7 K"]
    assert table["Effect"].tolist()[:2] == ["Lowers the score", "Raises the score"]
    assert table["Effect"].tolist()[-1] == "No effect"
    assert len(app.get("vega_lite_chart")) == 1


def test_failure_and_anomaly_decisions_are_shown_independently(monkeypatch):
    body = analysis_body(failure_probability=0.2, alert=False)
    app = open_dashboard(monkeypatch, serve(body))
    submit(app)
    assert "No failure alert" in values(app.success)
    assert values(app.warning) == ["Unusual readings"]


@pytest.mark.parametrize(("missing", "message"), [
    ("explanation", EXPLANATION_ERROR), ("anomaly", DETECTOR_ERROR),
])
def test_prediction_stays_visible_when_part_of_the_analysis_is_unavailable(monkeypatch, missing, message):
    body = analysis_body()
    del body[missing]
    body[f"{missing}_error"] = message
    app = open_dashboard(monkeypatch, serve(body))
    submit(app)
    assert "Failure alert" in values(app.warning)
    assert app.metric[0].value == "40.0000%"
    assert values(app.info) == [message]
    assert len(app.get("vega_lite_chart")) == (missing != "explanation")
    assert ("Anomaly score" in [metric.label for metric in app.metric]) == (missing != "anomaly")


def test_result_is_cleared_when_the_deployed_model_changes(monkeypatch):
    version = ["3"]
    app = open_dashboard(monkeypatch, lambda request: serve(analysis_body(), version[0])(request))
    submit(app)
    assert app.metric
    version[0] = "4"
    next(button for button in app.button if button.label == "Refresh API status").click().run()
    assert not app.exception and not app.metric
    assert "Deployed registry model version 4" in values(app.caption)


def test_inconsistent_anomaly_flag_is_rejected(monkeypatch):
    body = analysis_body()
    body["anomaly"]["is_anomaly"] = False
    app = open_dashboard(monkeypatch, serve(body))
    submit(app)
    assert "unexpected response" in app.error[0].value
    assert not app.metric


def test_rejected_reading_replaces_the_previous_result(monkeypatch):
    respond = serve(analysis_body())

    def handler(request):
        if request.url.path == "/analyze" and json.loads(request.content)["air_temperature_k"] == 0:
            return httpx.Response(422, json={"detail": [{"loc": ["body", "air_temperature_k"]}]})
        return respond(request)

    app = open_dashboard(monkeypatch, handler)
    submit(app)
    assert app.metric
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
