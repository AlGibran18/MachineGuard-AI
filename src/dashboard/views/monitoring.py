"""Show model quality, input drift, API traffic, and service health."""

import streamlit as st

from src.api.schemas import DeploymentResponse, DriftReport, QualityReport
from src.dashboard import client as api
from src.dashboard.components import card, kpi, page_header, require_api, services_table, short_id, simulated_notice
from src.dashboard.trends import drift_chart, drift_table, latency_chart, request_chart


METRICS = {
    "average_precision": "Average Precision", "roc_auc": "ROC-AUC", "precision": "Precision", "recall": "Recall", "f1": "F1",
}


def read(source, client):
    """Return the resource, or the reason why it is unavailable."""
    try:
        return source(client), None
    except api.DashboardAPIError as error:
        return None, str(error)


def show_performance(deployment: DeploymentResponse, quality: QualityReport | None) -> None:
    model = deployment.model
    groups = [group for group in quality.groups if group.model_run_id == model.run_id] if quality else []
    columns = {f"{group.feedback_source.capitalize()} feedback": group for group in groups}
    st.dataframe([{
        "Metric": label, "Validation": model.metrics.get(f"validation_{name}"), "Test": model.metrics.get(f"test_{name}"),
        **{column: group.metrics.get(name) for column, group in columns.items()},
    } for name, label in METRICS.items()], hide_index=True, placeholder="Unavailable", column_config={
        name: st.column_config.NumberColumn(format="%.4f") for name in ("Validation", "Test", *columns)
    })
    notes = [f"{column} covers {group.observations:,} outcomes with {group.failures:,} recorded as failure"
             + ("" if group.status == "evaluated" else ", and needs both failure and no-failure outcomes") + "."
             for column, group in columns.items()]
    st.caption(" ".join([
        "Validation and test results come from the fixed AI4I benchmark at the served alert threshold of "
        f"{model.decision_threshold:.2%}.",
        *([] if "test_average_precision" in model.metrics else ["This run has no recorded test results."]),
        *(notes or ["No outcome has been recorded for this model."]),
        "Feedback metrics describe only the labeled predictions, so a small or selective sample can mislead.",
    ]))


def show_drift(report: DriftReport | None, error: str | None) -> None:
    if report is None:
        st.warning(error)
        return
    if report.status == "insufficient_data":
        st.info(f"Insufficient data. The served model has {report.predictions:,} of the {report.minimum_predictions:,} "
                "predictions needed for a comparison.")
        return
    simulated_notice(report.simulated_predictions, report.predictions, "compared predictions")
    table = drift_table(report)
    st.altair_chart(drift_chart(table), width="stretch")
    st.caption(
        f"The newest {report.predictions:,} predictions of the served model against {report.reference_observations:,} training rows. "
        "The limit is the distance that 95% of random training samples of the same size stay below. It gives context and is not an "
        "alarm, because manually entered readings rarely follow the training distribution."
    )
    with st.expander("Distances and limits"):
        st.dataframe(table, hide_index=True, column_order=["Input", "Distance", "Sampling limit", "Unit", "Status"], column_config={
            name: st.column_config.NumberColumn(format="%.4f") for name in ("Distance", "Sampling limit")
        })


page_header("Model Monitoring", "Model quality, input drift, API traffic, and the health of each service.")
require_api()

with api.create_client() as client:
    routes, routes_error = read(api.service_metrics, client)
    quality, quality_error = read(api.quality_report, client)
    drift, drift_error = read(api.drift_report, client)
    deployment, deployment_error = read(api.deployment, client)
traffic = api.traffic_history()

requests = sum(route.requests for route in routes or [])
errors, rejected = sum(route.errors for route in routes or []), sum(route.rejected for route in routes or [])
analysis = next((route for route in routes or [] if route.route == "/analyze"), None)
error_rate, latency, coverage, shift = st.columns(4)
with error_rate:
    if requests:
        kpi("errors", "Server error rate", f"{errors / requests:.1%}", f"{errors:,} of {requests:,} · {rejected:,} rejected",
            "danger" if errors else "good", "red" if errors else "gray")
    else:
        kpi("errors", "Server error rate", "No data", "No requests since the API started" if routes else "Unavailable")
with latency:
    if analysis and analysis.p95_ms is not None:
        kpi("latency", "p95 analysis latency", f"{analysis.p95_ms:.0f} ms", f"Mean {analysis.mean_ms:.0f} ms since start", "good")
    else:
        kpi("latency", "p95 analysis latency", "No data", "No analysis since the API started" if routes else "Unavailable")
with coverage:
    if quality and quality.total_predictions:
        kpi("coverage", "Feedback coverage", f"{quality.labeled_predictions / quality.total_predictions:.1%}",
            f"{quality.labeled_predictions:,} of {quality.total_predictions:,} stored", "good")
    else:
        kpi("coverage", "Feedback coverage", "No data", "No predictions stored" if quality else "Unavailable")
with shift:
    if drift is None:
        kpi("drift", "Input drift", "Unavailable", "No drift reference")
    elif drift.status == "insufficient_data":
        kpi("drift", "Input drift", "Insufficient data", f"{drift.predictions:,} of {drift.minimum_predictions:,} predictions")
    else:
        above = sum(item.exceeds_limit for item in drift.features)
        kpi("drift", "Input drift", f"{above} of {len(drift.features)}", "Above the sampling limit",
            "warning" if above else "good", "orange" if above else "gray")

performance, shift_detail = st.columns(2)
with performance, card("performance", "Model performance", height="stretch"):
    if deployment is None:
        st.warning(deployment_error)
    else:
        show_performance(deployment, quality)
        if quality_error:
            st.warning(quality_error)
    with st.expander("Feedback quality for every model"):
        if quality and quality.groups:
            st.dataframe([{
                "Model version": group.model_version or "Not registered", "Model run ID": short_id(group.model_run_id),
                "Feedback source": group.feedback_source, "Outcomes": group.observations, "Failures": group.failures,
                "Average Precision": group.metrics["average_precision"], "Precision": group.metrics["precision"],
                "Recall": group.metrics["recall"], "False alarms": group.metrics["false_positives"],
                "Status": "Evaluated" if group.status == "evaluated" else "Insufficient data",
            } for group in quality.groups], hide_index=True, placeholder="Insufficient data", column_config={
                name: st.column_config.NumberColumn(format="%.4f") for name in ("Average Precision", "Precision", "Recall")
            })
        else:
            st.info(quality_error or "Record outcomes in the prediction history to evaluate model quality.")
with shift_detail, card("drift", "Data drift", height="stretch"):
    show_drift(drift, drift_error)

if traffic.message:
    with card("traffic", "Traffic and latency over time"):
        st.info(traffic.message)
else:
    volume, speed = st.columns(2)
    with volume, card("traffic", "Requests over the last hour", height="stretch"):
        if traffic.requests:
            st.altair_chart(request_chart(traffic), width="stretch")
        else:
            st.info("Prometheus has no request samples from the last hour.")
    with speed, card("latency", "Latency over the last hour", height="stretch"):
        if traffic.latency:
            st.altair_chart(latency_chart(traffic), width="stretch")
            st.caption("Five-minute window over successful model requests. The project defines no latency limit.")
        else:
            st.info("Prometheus has no successful model request in a five-minute window.")

with card("services", "Service health"):
    services = api.service_status(st.session_state.api_health)
    if deployment:
        detector = deployment.detector
        services.insert(1, api.ServiceStatus(
            "Anomaly detector", "Anomaly scores", "Ready" if detector else "Unavailable", "green" if detector else "orange",
            f"Version {detector.version}" if detector else "Prepare the detector and restart the API",
            detector.run_id if detector else None,
        ))
    if traffic.message:
        state = ("Unavailable", "gray", "Traffic history and alert state are not available")
    elif traffic.firing:
        state = ("Alert firing", "red", ", ".join(traffic.firing))
    else:
        state = ("Ready", "green", "No alert is firing")
    services.append(api.ServiceStatus("Prometheus", "Metrics and alerts", *state))
    services_table(services)
    st.caption("An alert fires when the API is unreachable for 30 seconds, or when at least 10% of predictions fail with a server "
               "error across at least 20 requests in five minutes.")

with st.expander("Requests by route since the API started"):
    if routes is None:
        st.warning(routes_error)
    else:
        st.dataframe([{
            "Route": route.route, "Requests": route.requests, "Successful": route.requests - route.rejected - route.errors,
            "Rejected": route.rejected, "Server errors": route.errors, "Mean (ms)": route.mean_ms, "p95 (ms)": route.p95_ms,
        } for route in routes], hide_index=True, placeholder="No data", column_config={
            name: st.column_config.NumberColumn(format="%.1f") for name in ("Mean (ms)", "p95 (ms)")
        })
        st.caption("p95 values are estimated from the histogram buckets.")
