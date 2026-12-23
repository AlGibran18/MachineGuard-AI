import json
import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pydantic")

import httpx
from streamlit.testing.v1 import AppTest

from src.dashboard import client


ENTRYPOINT = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"


def open_dashboard(monkeypatch, handler, page="analysis"):
    monkeypatch.setattr(client, "create_client", lambda: httpx.Client(
        base_url="http://testserver", transport=httpx.MockTransport(handler),
    ))
    app = AppTest.from_file(str(ENTRYPOINT), default_timeout=15).run()
    assert not app.exception
    if page != "overview":
        app.switch_page(f"views/{page}.py").run()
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


DEPLOYMENT = {
    "api_version": "1.0.0", "image_revision": None,
    "model": {"run_id": "example-run", "version": "3", "model_family": "xgboost", "decision_threshold": 0.4,
              "source_commit": "d" * 40, "dataset_sha256": "c" * 64,
              "metrics": {"validation_average_precision": 0.76, "test_average_precision": 0.75}},
    "detector": {"model": "example-detector", "version": "2", "run_id": "detector-run", "anomaly_threshold": 0.625},
    "registry": {"model": "example-model", "champion": "3", "versions": [
        {"version": "4", "run_id": "candidate-run", "status": "READY"},
        {"version": "3", "run_id": "example-run", "status": "READY"},
    ]},
    "registry_error": None,
}
METRICS = """# TYPE machineguard_http_requests_total counter
machineguard_http_requests_total{route="/analyze",status="200"} 3.0
machineguard_http_requests_total{route="/analyze",status="422"} 1.0
machineguard_http_requests_total{route="/predict",status="500"} 2.0
machineguard_http_requests_total{route="/health",status="200"} 90.0
# TYPE machineguard_http_request_duration_seconds histogram
machineguard_http_request_duration_seconds_count{route="/analyze",status="200"} 3.0
machineguard_http_request_duration_seconds_sum{route="/analyze",status="200"} 0.12
machineguard_http_request_duration_seconds_count{route="/analyze",status="422"} 1.0
machineguard_http_request_duration_seconds_sum{route="/analyze",status="422"} 0.0
"""
READ_ROUTES = {
    "/predictions": {"total": 0, "limit": 5, "offset": 0, "items": []},
    "/feedback/quality": {"total_predictions": 0, "labeled_predictions": 0, "unlabeled_predictions": 0, "groups": []},
    "/deployment": DEPLOYMENT,
}


def serve(body, model_version="3"):
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={
                "status": "ready", "model_run_id": "example-run", "model_version": model_version,
            })
        if request.url.path == "/metrics":
            return httpx.Response(200, text=METRICS)
        if request.url.path in READ_ROUTES:
            return httpx.Response(200, json=READ_ROUTES[request.url.path])
        assert request.url.path == "/analyze" and request.method == "POST"
        return httpx.Response(200, json=body)
    return handler


def values(elements):
    return [element.value for element in elements]


def badges(app):
    text = " ".join(values(app.markdown))
    return [re.sub(r"^:material/\w+:\s*", "", label) for label in re.findall(r":\w+-badge\[([^\]]*)\]", text)]


def shown_metrics(app):
    return {metric.label: metric.value for metric in app.metric}


def test_submits_readings_and_displays_every_api_result(monkeypatch):
    calls = []
    respond = serve(analysis_body())

    def handler(request):
        calls.append(request)
        return respond(request)

    app = open_dashboard(monkeypatch, handler)
    assert {request.method for request in calls} == {"GET"}
    submit(app)
    assert json.loads(next(call for call in calls if call.method == "POST").content) == READINGS
    assert [request.url.path for request in calls].count("/analyze") == 1
    assert {"Failure alert", "Unusual readings"} <= set(badges(app))
    assert [(metric.label, metric.value) for metric in app.metric] == [
        ("Failure score", "40.00%"), ("Alert threshold", "40.00%"),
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
    assert {"No failure alert", "Unusual readings"} <= set(badges(app))
    assert "Failure alert" not in badges(app)


@pytest.mark.parametrize(("missing", "message"), [
    ("explanation", EXPLANATION_ERROR), ("anomaly", DETECTOR_ERROR),
])
def test_prediction_stays_visible_when_part_of_the_analysis_is_unavailable(monkeypatch, missing, message):
    body = analysis_body()
    del body[missing]
    body[f"{missing}_error"] = message
    app = open_dashboard(monkeypatch, serve(body))
    submit(app)
    assert "Failure alert" in badges(app)
    assert app.metric[0].value == "40.00%"
    assert message in values(app.info)
    assert len(app.get("vega_lite_chart")) == (missing != "explanation")
    assert ("Anomaly score" in [metric.label for metric in app.metric]) == (missing != "anomaly")


def test_result_is_cleared_when_the_deployed_model_changes(monkeypatch):
    version = ["3"]
    app = open_dashboard(monkeypatch, lambda request: serve(analysis_body(), version[0])(request))
    submit(app)
    assert app.metric
    version[0] = "4"
    next(button for button in app.button if button.label == "Refresh").click().run()
    assert not app.exception and not app.metric
    assert "Registry model version 4" in values(app.caption)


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
        "anomaly_score": 0.7, "is_anomaly": True, "actual_failure": None, "feedback_source": None, "feedback_at": None,
    }
    submissions = []

    respond = serve(analysis_body())

    def handler(request):
        if request.url.path in ("/health", "/deployment"):
            return respond(request)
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

    app = open_dashboard(monkeypatch, handler, "history")
    row = app.dataframe[0].value.iloc[0]
    assert (row["Torque (Nm)"], row["Decision"], row["Anomaly"], row["Outcome"]) == (
        44.1, "Failure alert", "Anomaly", "Not recorded")
    next(widget for widget in app.selectbox if widget.label == "Actual machine condition").select(1)
    next(button for button in app.button if button.label == "Save feedback").click().run()
    assert not app.exception
    assert submissions == [{"actual_failure": 1, "feedback_source": "demo"}]
    assert "Feedback saved." in [message.value for message in app.success]


def test_overview_counts_only_predictions_that_were_checked(monkeypatch):
    def record(index, alert, is_anomaly):
        return {
            "prediction_id": f"{index:032x}", "predicted_at": f"2026-01-01T00:0{index}:00.000000+00:00",
            "failure_probability": 0.8 if alert else 0.1, "alert": alert, "decision_threshold": 0.4,
            "model_run_id": "example-run", "model_version": "3", "readings": READINGS,
            "anomaly_score": None if is_anomaly is None else 0.7, "is_anomaly": is_anomaly,
            "actual_failure": None, "feedback_source": None, "feedback_at": None,
        }

    respond = serve(analysis_body())
    items = [record(3, True, True), record(2, False, None), record(1, True, False)]

    def handler(request):
        if request.url.path == "/predictions":
            return httpx.Response(200, json={"total": 3, "limit": 100, "offset": 0, "items": items})
        return respond(request)

    app = open_dashboard(monkeypatch, handler, "overview")
    shown = shown_metrics(app)
    assert (shown["Predictions stored"], shown["Failure alerts"], shown["Anomalies flagged"]) == ("3", "2", "1")
    assert "2 checked in the last 3" in badges(app)
    recent = app.table[0].value
    assert ["Not checked" in value for value in recent["Anomaly"]] == [False, True, False]
    assert len(app.get("vega_lite_chart")) == 1


def test_monitoring_summarizes_model_routes_only(monkeypatch):
    app = open_dashboard(monkeypatch, serve(analysis_body()), "monitoring")
    assert shown_metrics(app) == {
        "Model requests": "6", "Rejected requests": "1", "Server errors": "2", "Mean analysis time": "30.0 ms",
    }
    row = app.dataframe[0].value.iloc[0]
    assert (row["Route"], row["Requests"], row["Successful"], row["Rejected"]) == ("/analyze", 4, 3, 1)


def test_registry_shows_the_champion_and_live_stages(monkeypatch):
    monkeypatch.setenv("MACHINEGUARD_STAGING_URL", "http://staging")
    monkeypatch.setenv("MACHINEGUARD_CANARY_URL", "http://canary")
    monkeypatch.setenv("MACHINEGUARD_PRODUCTION_URL", "http://production")

    def stage(url, **_options):
        request = httpx.Request("GET", url)
        if "staging" in url:
            return httpx.Response(200, request=request, json={"model_run_id": "staged-run", "model_version": "4"})
        if "canary" in url:
            return httpx.Response(200, request=request, json={
                "challenger_enabled": False, "configured_percentage": 10, "disabled_reason": "challenger_unavailable"})
        raise httpx.ConnectError("not running", request=request)

    monkeypatch.setattr(client.httpx, "get", stage)
    app = open_dashboard(monkeypatch, serve(analysis_body()), "registry")
    assert shown_metrics(app) == {
        "Serving version": "3", "Champion version": "3", "Registered versions": "2", "Anomaly detector": "Version 2",
    }
    services, versions = app.table[0].value, app.table[1].value
    assert [re.search(r"\[(.*)\]", status).group(1) for status in services["Status"]] == [
        "Ready", "Ready", "Fallback", "Not running"]
    assert versions["Version"].tolist() == ["4", "3"]
    assert "Champion" in versions["Role"].iloc[1] and "Champion" not in versions["Role"].iloc[0]
    assert app.dataframe[0].value["Test"].iloc[0] == 0.75


def test_registry_stays_readable_without_registry_data(monkeypatch):
    respond = serve(analysis_body())
    body = {**DEPLOYMENT, "detector": None, "registry": None, "registry_error": "The model registry could not be read."}
    app = open_dashboard(monkeypatch, lambda request: httpx.Response(200, json=body)
                         if request.url.path == "/deployment" else respond(request), "registry")
    assert shown_metrics(app)["Champion version"] == "Unknown"
    assert values(app.warning) == ["The model registry could not be read."]


@pytest.mark.parametrize("page", ["overview", "history", "monitoring", "registry"])
def test_read_only_pages_stop_cleanly_when_api_is_unavailable(monkeypatch, page):
    def handler(request):
        raise httpx.ConnectError("offline", request=request)

    app = open_dashboard(monkeypatch, handler, page)
    assert "API offline" in badges(app) and len(app.warning) == 1
    assert not app.metric and not app.dataframe
