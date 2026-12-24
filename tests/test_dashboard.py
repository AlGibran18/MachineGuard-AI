import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pydantic")

import httpx
from streamlit.testing.v1 import AppTest

from src.dashboard import client
from src.dashboard.batch import SAMPLE


ENTRYPOINT = Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py"


def open_dashboard(monkeypatch, handler, page="analysis", api_client=httpx.Client):
    monkeypatch.setattr(client, "create_client", lambda: api_client(
        base_url="http://testserver", transport=httpx.MockTransport(handler),
    ))
    app = AppTest.from_file(str(ENTRYPOINT), default_timeout=15).run()
    assert not app.exception
    if page != "overview":
        app.switch_page(f"views/{page}.py").run()
        assert not app.exception
    return app


def submit(app):
    next(button for button in app.button if button.label == "Run analysis").click().run()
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


def record(index=1, **changes):
    return {
        "prediction_id": f"{index:032x}", "predicted_at": f"2026-01-01T00:{index:02d}:00.000000+00:00",
        "failure_probability": 0.8, "alert": True, "decision_threshold": 0.4, "model_run_id": "example-run",
        "model_version": "3", "readings": READINGS, "anomaly_score": 0.7, "is_anomaly": True, "anomaly_threshold": 0.625,
        "detector_version": "2", "detector_run_id": "detector-run", "actual_failure": None, "feedback_source": None,
        "feedback_at": None, **changes,
    }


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
machineguard_http_request_duration_seconds_bucket{le="0.05",route="/analyze",status="200"} 2.0
machineguard_http_request_duration_seconds_bucket{le="0.1",route="/analyze",status="200"} 3.0
machineguard_http_request_duration_seconds_bucket{le="+Inf",route="/analyze",status="200"} 3.0
machineguard_http_request_duration_seconds_count{route="/analyze",status="200"} 3.0
machineguard_http_request_duration_seconds_sum{route="/analyze",status="200"} 0.12
machineguard_http_request_duration_seconds_bucket{le="0.05",route="/analyze",status="422"} 1.0
machineguard_http_request_duration_seconds_bucket{le="0.1",route="/analyze",status="422"} 1.0
machineguard_http_request_duration_seconds_bucket{le="+Inf",route="/analyze",status="422"} 1.0
machineguard_http_request_duration_seconds_count{route="/analyze",status="422"} 1.0
machineguard_http_request_duration_seconds_sum{route="/analyze",status="422"} 0.0
"""
DRIFT = {"status": "insufficient_data", "predictions": 12, "minimum_predictions": 100, "window_predictions": 500,
         "reference_observations": 7000, "first_predicted_at": None, "last_predicted_at": None, "features": []}
GATE = {
    "path": f"evidence/registry/{'e' * 32}.json", "operation": "promotion", "decision": "eligible",
    "evaluated_at": "2026-01-01T00:00:00+00:00", "compared_with": "2", "replaced_version": "2", "false_positive_budget": 14,
    "reasons": [], "metrics": {"average_precision": 0.76, "true_positives": 38, "false_positives": 14},
    "champion_metrics": {"average_precision": 0.7},
}


def version_body(version, evidence=GATE):
    return {
        "version": version, "run_id": "example-run", "status": "READY", "model_family": "xgboost", "previous_champion": "2",
        "decision_threshold": 0.4, "source_commit": "d" * 40, "dataset_sha256": "c" * 64, "manifest_sha256": "f" * 64,
        "metrics": {"validation_average_precision": 0.76, "test_average_precision": 0.75}, "evidence": evidence, "evidence_error": None,
    }


READ_ROUTES = {
    "/predictions": {"total": 0, "limit": 5, "offset": 0, "items": []},
    "/feedback/quality": {"total_predictions": 0, "labeled_predictions": 0, "unlabeled_predictions": 0, "groups": []},
    "/deployment": DEPLOYMENT, "/drift": DRIFT, "/registry/versions/3": version_body("3"),
    "/registry/versions/4": version_body("4", None),
    "/promotions": [
        {"source": source, "registry_model": f"{source}-model", "status": "none", "approved_version": None,
         "production_version": None, "promotion_id": None, "approval_run_id": None, "reviews": [], "decisions": []}
        for source in ("demo", "observed")
    ],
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
    summary = next(text for text in values(app.markdown) if "Largest effects" in text)
    assert summary.index("Torque") < summary.index("Air temperature") < summary.index("Rotational speed")
    assert "89%" in summary


def test_calculated_values_are_labeled_and_do_not_replace_readings(monkeypatch):
    body = analysis_body()
    body["explanation"]["contributions"] += [
        {"feature": "mechanical_power_w", "value": 6248.4321, "contribution": 0.4},
        {"feature": "temperature_difference_k", "value": 8.3, "contribution": -0.2},
    ]
    app = open_dashboard(monkeypatch, serve(body))
    submit(app)
    table = app.dataframe[0].value.set_index("Input")
    assert table.loc["Mechanical power", "Reading"] == "6,248 W"
    assert table.loc["Temperature difference", "Reading"] == "8.3 K"
    assert "Calculated from the six readings: mechanical power, temperature difference." in values(app.caption)

    body["explanation"]["contributions"][0]["value"] = 45.0
    submit(app)
    assert "unexpected response" in app.error[0].value


def test_changed_form_marks_the_previous_result(monkeypatch):
    app = open_dashboard(monkeypatch, serve(analysis_body()))
    submit(app)
    assert not app.warning
    torque = next(widget for widget in app.number_input if widget.label == "Torque (Nm)")
    torque.set_value(50.0).run()
    assert "belong to the previous readings" in app.warning[0].value and app.metric
    assert any("Torque 44.1 Nm" in caption for caption in values(app.caption))
    torque.set_value(44.1).run()
    assert not app.warning


def test_explanation_of_other_readings_is_rejected(monkeypatch):
    body = analysis_body()
    body["explanation"]["contributions"][0]["value"] = 50.0
    app = open_dashboard(monkeypatch, serve(body))
    submit(app)
    assert "unexpected response" in app.error[0].value and not app.metric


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


def select_row(app, name, row=0):
    app.session_state[f"{name}_0"] = {"selection": {"rows": [row], "columns": [], "cells": []}}
    app.run()
    assert not app.exception


def serve_history(items, seen=None, explanation_error=None):
    respond = serve(analysis_body())

    def handler(request):
        path = request.url.path
        if path == "/predictions":
            if seen is not None:
                seen.append(dict(request.url.params))
            return httpx.Response(200, json={"total": 45 if seen is not None else len(items), "limit": 20, "offset": 0, "items": items})
        if path.startswith("/predictions/"):
            item = next(item for item in items if item["prediction_id"] == path.split("/")[2])
            if path.endswith("/feedback"):
                item.update(**json.loads(request.content), feedback_at="2026-01-01T01:00:00+00:00")
                return httpx.Response(200, json=item)
            return httpx.Response(200, json={
                **item, "explanation": None if explanation_error else analysis_body()["explanation"],
                "explanation_error": explanation_error,
            })
        return respond(request)
    return handler


def test_history_opens_details_and_records_feedback(monkeypatch):
    items = [record(2), record(1, is_anomaly=None, anomaly_score=None, alert=False)]
    app = open_dashboard(monkeypatch, serve_history(items), "history")
    table = app.dataframe[0].value
    assert table["Torque (Nm)"].tolist() == [44.1, 44.1]
    assert [list(value) for value in table["Decision"]] == [["Failure alert"], ["Normal"]]
    assert [list(value) for value in table["Anomaly"]] == [["Anomaly"], ["Not checked"]]

    select_row(app, "history")
    assert {"Failure alert", "Anomaly"} <= set(badges(app))
    readings, results = (dict(zip(table.value["Item"], table.value["Value"])) for table in app.table)
    assert readings["Torque"] == "44.1 Nm" and readings["Product type"] == "M"
    assert (results["Failure score"], results["Anomaly threshold"], results["Registry version"]) == ("80.00%", "0.6250", "3")
    assert values(app.code) == [items[0]["prediction_id"], "example-run", "detector-run"]
    assert len(app.get("vega_lite_chart")) == 1

    save = next(button for button in app.button if button.label == "Save feedback")
    save.click().run()
    assert "Choose the actual machine condition." in values(app.warning) and items[0]["actual_failure"] is None
    next(widget for widget in app.radio if widget.label == "Actual machine condition").set_value(1)
    next(button for button in app.button if button.label == "Save feedback").click().run()
    assert not app.exception
    assert (items[0]["actual_failure"], items[0]["feedback_source"]) == (1, "demo")
    assert "Feedback saved." in values(app.success)
    assert not app.table  # The closed dialog does not open again.


def test_details_of_another_model_have_no_explanation(monkeypatch):
    message = "The loaded model did not make this prediction, so its explanation is unavailable."
    item = record(1, model_run_id="earlier-run", anomaly_threshold=None, detector_version=None, detector_run_id=None,
                  actual_failure=0, feedback_source="observed", feedback_at="2026-01-01T01:00:00+00:00")
    app = open_dashboard(monkeypatch, serve_history([item], explanation_error=message), "history")
    select_row(app, "history")
    assert message in values(app.info) and not app.get("vega_lite_chart")
    assert "No failure" in badges(app) and "earlier-run" in values(app.code)
    assert not any(button.label == "Save feedback" for button in app.button)


def test_history_filters_are_sent_to_the_api(monkeypatch):
    seen = []
    app = open_dashboard(monkeypatch, serve_history([record()], seen), "history")
    assert seen[-1] == {"limit": "20", "offset": "0"}
    for label, value in (("Decision", True), ("Anomaly result", "flagged"), ("Source", "csv")):
        next(widget for widget in app.selectbox if widget.label == label).select(value)
    app.session_state["filter_outcome"] = "missing"
    app.session_state["filter_machine"] = "Press-01"
    app.date_input[0].set_value((date(2026, 1, 1), date(2026, 1, 2)))
    app.run()
    assert not app.exception
    assert seen[-1] == {"limit": "20", "offset": "0", "outcome": "missing", "alert": "true", "anomaly": "flagged",
                        "date_from": "2026-01-01", "date_to": "2026-01-02", "source": "csv", "machine_id": "Press-01"}
    app.session_state["filter_machine"] = "=1+1"
    app.run()
    assert "machine_id" not in seen[-1] and "This filter is not applied" in app.warning[0].value


@pytest.mark.parametrize("stored", [21, 41])
def test_history_returns_to_the_last_page_that_has_predictions(monkeypatch, stored):
    items = [record(index) for index in range(1, stored + 1)]
    respond = serve_history(items)

    def handler(request):
        if request.url.path != "/predictions":
            return respond(request)
        offset, open_items = int(request.url.params["offset"]), [item for item in items if item["actual_failure"] is None]
        return httpx.Response(200, json={"total": len(open_items), "limit": 20, "offset": offset, "items": open_items[offset:offset + 20]})

    app = open_dashboard(monkeypatch, handler, "history")
    app.session_state["filter_outcome"] = "missing"
    app.session_state["page_outcome-missing"] = stored // 20 + 1
    app.run()
    assert len(app.dataframe[0].value) == 1
    items[-1].update(actual_failure=1, feedback_source="demo", feedback_at="2026-01-01T01:00:00+00:00")
    app.run()
    assert not app.exception and len(app.dataframe[0].value) == 20


def test_overview_uses_one_scope_and_ranks_open_investigations(monkeypatch):
    items = [
        record(6, failure_probability=0.95, is_anomaly=False), record(5, alert=False, failure_probability=0.1),
        record(4, failure_probability=0.5), record(3, failure_probability=0.7), record(2, actual_failure=1, feedback_source="demo"),
        record(1, alert=False, failure_probability=0.1, is_anomaly=None, anomaly_score=None),
    ]
    app = open_dashboard(monkeypatch, serve_history(items), "overview")
    assert shown_metrics(app) == {
        "Predictions in view": "6", "Failure alerts": "4", "Anomalies": "4", "Outcomes recorded": "1"}
    assert {"Newest of 6 stored", "67% of 6 in view", "80% of 5 checked", "5 in view without one"} <= set(badges(app))
    queue, recent = app.dataframe[0].value, app.dataframe[1].value
    assert [list(value)[0] for value in queue["Reason"]] == ["Alert and anomaly", "Alert and anomaly", "Alert", "Anomaly"]
    assert queue["Failure score"].tolist() == [0.7, 0.5, 0.95, 0.1]
    assert len(recent) == 5 and len(app.get("vega_lite_chart")) == 1
    select_row(app, "queue", 2)
    assert app.code[0].value == items[0]["prediction_id"]


def test_monitoring_separates_benchmark_feedback_and_traffic(monkeypatch):
    respond = serve(analysis_body())
    metrics = dict.fromkeys(("average_precision", "roc_auc", "precision", "recall", "f1", "false_positives"), 0.5)
    group = {"model_run_id": "example-run", "model_version": "3", "feedback_source": "demo", "observations": 4,
             "failures": 2, "decision_threshold": 0.4, "status": "evaluated", "metrics": metrics}
    other = {**group, "model_run_id": "earlier-run", "feedback_source": "observed"}
    quality = {"total_predictions": 10, "labeled_predictions": 4, "unlabeled_predictions": 6, "groups": [group, other]}
    app = open_dashboard(monkeypatch, lambda request: httpx.Response(200, json=quality)
                         if request.url.path == "/feedback/quality" else respond(request), "monitoring")
    assert shown_metrics(app) == {
        "Server error rate": "33.3%", "p95 analysis latency": "90 ms", "Feedback coverage": "40.0%",
        "Input drift": "Insufficient data"}
    performance = app.dataframe[0].value
    assert (performance["Test"].iloc[0], performance["Demo feedback"].iloc[0]) == (0.75, 0.5)
    assert "Observed feedback" not in performance
    assert any("12 of the 100 predictions" in text for text in values(app.info))
    assert any("Prometheus is not configured" in text for text in values(app.info))
    routes = next(frame.value for frame in app.dataframe if "Route" in frame.value).iloc[0]
    assert (routes["Route"], routes["Requests"], routes["Successful"], routes["Rejected"]) == ("/analyze", 4, 3, 1)


def test_monitoring_explains_a_run_without_test_results(monkeypatch):
    respond = serve(analysis_body())
    body = {**DEPLOYMENT, "model": {**DEPLOYMENT["model"], "metrics": {"validation_average_precision": 0.76}}}
    app = open_dashboard(monkeypatch, lambda request: httpx.Response(200, json=body)
                         if request.url.path == "/deployment" else respond(request), "monitoring")
    assert app.dataframe[0].value["Test"].isna().all()
    assert any("This run has no recorded test results." in caption for caption in values(app.caption))


def test_monitoring_shows_drift_above_its_limit(monkeypatch):
    respond = serve(analysis_body())
    drift = {**DRIFT, "status": "evaluated", "predictions": 120, "features": [
        {"feature": "machine_type", "metric": "total_variation", "distance": 0.01, "sampling_limit": 0.05, "exceeds_limit": False},
        {"feature": "torque_nm", "metric": "wasserstein_1", "distance": 3.0, "sampling_limit": 1.5, "exceeds_limit": True},
    ]}
    app = open_dashboard(monkeypatch, lambda request: httpx.Response(200, json=drift)
                         if request.url.path == "/drift" else respond(request), "monitoring")
    assert shown_metrics(app)["Input drift"] == "1 of 2"
    table = next(frame.value for frame in app.dataframe if "Sampling limit" in frame.value)
    assert table["Status"].tolist() == ["Within limit", "Above limit"] and table["Unit"].tolist() == ["proportion", "Nm"]
    assert len(app.get("vega_lite_chart")) == 1


def test_monitoring_keeps_its_page_when_drift_is_unavailable(monkeypatch):
    respond = serve(analysis_body())
    app = open_dashboard(monkeypatch, lambda request: httpx.Response(503, json={"detail": "The drift reference is unavailable."})
                         if request.url.path == "/drift" else respond(request), "monitoring")
    assert shown_metrics(app)["Input drift"] == "Unavailable"
    assert values(app.warning) == ["The drift reference is unavailable."]


def test_traffic_history_reads_prometheus(monkeypatch):
    def handler(request):
        query = request.url.params["query"]
        if query.startswith("ALERTS"):
            result = [{"metric": {"alertname": "MachineGuardAPIDown"}, "value": [1, "1"]}]
        elif query.startswith("histogram_quantile"):
            result = [{"metric": {}, "values": [[1767225600, "NaN"], [1767225660, "0.05"]]}]
        else:
            result = [{"metric": {"status": "200"}, "values": [[1767225600, "3"]]}]
        return httpx.Response(200, json={"status": "success", "data": {"result": result}})

    real = httpx.Client
    monkeypatch.setenv("MACHINEGUARD_PROMETHEUS_URL", "http://prometheus:9090")
    monkeypatch.setattr(client.httpx, "Client", lambda **options: real(transport=httpx.MockTransport(handler), **options))
    history = client.traffic_history()
    assert history.message is None and history.firing == ["MachineGuardAPIDown"]
    assert [(point["Status"], point["Requests"]) for point in history.requests] == [("200", 3.0)]
    assert [point["p95 (ms)"] for point in history.latency] == [50.0]
    assert (history.end - history.start).total_seconds() == 3600
    app = open_dashboard(monkeypatch, serve(analysis_body()), "monitoring", api_client=real)
    assert len(app.get("vega_lite_chart")) == 2
    assert "Alert firing" in " ".join(app.table[0].value["Status"])

    def refuse(request):
        raise httpx.ConnectError("offline", request=request)

    for respond, message in ((refuse, "not running"), (lambda _request: httpx.Response(200, json={}), "usable data")):
        monkeypatch.setattr(client.httpx, "Client",
                            lambda respond=respond, **options: real(transport=httpx.MockTransport(respond), **options))
        assert message in client.traffic_history().message


def test_p95_uses_the_last_finite_bucket_for_slow_requests(monkeypatch):
    text = METRICS.replace('le="0.1",route="/analyze",status="200"} 3.0', 'le="0.1",route="/analyze",status="200"} 2.0')
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, text=text))
    with httpx.Client(base_url="http://testserver", transport=transport) as api:
        routes = {route.route: route for route in client.service_metrics(api)}
    assert math.isclose(routes["/analyze"].p95_ms, 100.0) and routes["/predict"].p95_ms is None


def test_registry_shows_the_champion_and_live_stages(monkeypatch):
    monkeypatch.setenv("MACHINEGUARD_STAGING_URL", "http://staging")
    monkeypatch.setenv("MACHINEGUARD_CANARY_URL", "http://canary")
    monkeypatch.setenv("MACHINEGUARD_PRODUCTION_URL", "http://production")

    def stage(url, **_options):
        request = httpx.Request("GET", url)
        if "staging" in url:
            return httpx.Response(200, request=request, json={
                "model_run_id": "staged-run", "model_version": "4", "approval_run_id": "approval-run"})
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
    identity = app.dataframe[0].value
    assert dict(zip(identity["Identity"], identity["Value"]))["Approval run ID"] == "approval-run"
    results = app.dataframe[1].value
    assert (results["Test"].iloc[0], results["Version 2 validation"].iloc[0]) == (0.75, 0.7)
    assert {"Eligible", "Nothing approved"} <= set(badges(app)) and not app.warning
    assert any("14 false alarms against a budget of 14" in caption for caption in values(app.caption))
    assert GATE["path"] in values(app.code)
    app.selectbox[0].select("4").run()
    assert "No gate evidence is recorded for this version." in values(app.info)
    assert [button.label for button in app.button] == ["Refresh"]  # Promotion and rollback stay outside the dashboard.


def test_registry_explains_a_champion_that_is_not_served(monkeypatch):
    respond = serve(analysis_body())
    body = {**DEPLOYMENT, "registry": {**DEPLOYMENT["registry"], "champion": "4"}}
    active = {**READ_ROUTES["/promotions"][0], "status": "production", "approved_version": "1", "production_version": "1",
              "promotion_id": "promotion-1", "approval_run_id": "approval-1",
              "reviews": [{"percentage": 10, "run_id": "review-10", "rollout_id": "rollout-10"}],
              "decisions": [{"action": "promote", "state": "applied", "recorded_at": "2026-01-01T00:00:00+00:00",
                             "promotion_id": "promotion-1", "model_version": "1"}]}

    def handler(request):
        if request.url.path == "/promotions":
            return httpx.Response(200, json=[active, READ_ROUTES["/promotions"][1]])
        return httpx.Response(200, json=body) if request.url.path == "/deployment" else respond(request)

    app = open_dashboard(monkeypatch, handler, "registry")
    assert "Version 4 is the champion, but this API serves version 3." in app.warning[0].value
    assert "In production" in badges(app) and {"promotion-1", "approval-1"} <= set(values(app.code))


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


SIMULATED = {"source": "simulator", "machine_id": "Tool-wear-01"}


def machine_body(minutes=0, **changes):
    moment = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat(timespec="microseconds")
    latest = record(**{**SIMULATED, "predicted_at": moment, **changes})
    point = {name: latest[name] for name in ("predicted_at", "failure_probability", "alert", "is_anomaly")}
    return {"machine_id": latest["machine_id"], "latest": latest, "trend": [point]}


def test_live_machines_separate_reporting_and_quiet_machines(monkeypatch):
    machines = [machine_body(), machine_body(5, machine_id="Normal-01")]
    monkeypatch.setitem(READ_ROUTES, "/machines", machines)
    app = open_dashboard(monkeypatch, serve(None), "machines")
    assert app.info[0].value.startswith("Simulated data")
    assert shown_metrics(app)["Machines reporting"] == "1 of 2" and shown_metrics(app)["With a failure alert"] == "1"
    assert values(app.subheader) == ["Tool-wear-01", "Normal-01"]
    assert badges(app).count("No new readings") == 1
    assert len(app.get("vega_lite_chart")) == 2

    monkeypatch.setitem(READ_ROUTES, "/machines", [])
    app = open_dashboard(monkeypatch, serve(None), "machines")
    assert "--profile simulator" in app.code[0].value and not app.metric


def test_simulated_predictions_are_marked_outside_the_live_view(monkeypatch):
    items = [record(1, **SIMULATED), record(2, source="manual")]
    app = open_dashboard(monkeypatch, serve_history(items), "overview")
    assert app.info[0].value == "Simulated data: 1 of the 2 predictions in view come from the sensor simulator."
    app = open_dashboard(monkeypatch, serve_history(items), "history")
    assert app.dataframe[0].value["Source"].tolist() == ["Simulator", "Manual"]


def batch_handler(seen):
    def handler(request):
        if request.url.path != "/analyze/batch":
            return serve(None)(request)
        body = json.loads(request.content)
        seen.append(body)
        items = [{
            "failure_probability": 0.1 * (index + 1), "alert": index > 2, "anomaly_score": 0.7, "is_anomaly": True,
            "leading": {"feature": "torque_nm", "value": 44.1, "contribution": -1.5}, "prediction_id": None,
        } for index in range(len(body["observations"]))]
        return httpx.Response(200, json={
            "model_run_id": "example-run", "model_version": "3", "decision_threshold": 0.35, "anomaly_threshold": 0.6,
            "detector_version": "2", "saved": body["save"], "items": items,
        })
    return handler


def test_batch_file_is_analyzed_and_sorted_by_score(monkeypatch):
    seen = []
    app = open_dashboard(monkeypatch, batch_handler(seen), "batch")
    analyze = next(button for button in app.button if button.label == "Analyze file")
    assert analyze.disabled
    app.file_uploader[0].set_value(("readings.csv", (SAMPLE + "Mill-03,X,1,2,3,4,5\n").encode(), "text/csv")).run()
    assert not seen and not app.metric
    next(button for button in app.button if button.label == "Analyze file").click().run()
    assert not app.exception
    assert len(seen[0]["observations"]) == 4 and seen[0]["save"] is False
    assert shown_metrics(app) == {"Rows analyzed": "4", "Failure alerts": "1", "Anomalies": "4", "Rows not used": "1"}
    results, rejected = (item.value for item in app.dataframe)
    assert results["Machine"].tolist() == ["Mill-02", "Mill-01", "Press-02", "Press-01"]
    assert results["Largest effect"][0] == "Torque (44.1 Nm) lowers the score"
    assert rejected.to_dict("records") == [{"Row": 6, "Reason": "Product type must be L, M, or H."}]

    # Another file hides the results of the previous one.
    app.file_uploader[0].set_value(("other.csv", SAMPLE.encode(), "text/csv")).run()
    assert not app.metric
    app.file_uploader[0].set_value(("broken.csv", b"a,b\n1,2\n", "text/csv")).run()
    assert "has no column for" in app.error[0].value and not app.metric
