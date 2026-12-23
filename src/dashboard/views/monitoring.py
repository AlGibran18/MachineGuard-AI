"""Show API traffic, latency, and quality from recorded outcomes."""

import streamlit as st

from src.dashboard import client as api
from src.dashboard.components import card, kpi, page_header, require_api, short_id


page_header("Model Monitoring", "API traffic since the service started, and model quality from recorded outcomes.")
require_api()

with api.create_client() as client:
    try:
        routes = api.service_metrics(client)
    except api.DashboardAPIError as error:
        st.warning(str(error))
        routes = None
    try:
        quality = api.quality_report(client)
    except api.DashboardAPIError as error:
        st.warning(str(error))
        quality = None

if routes is not None:
    requests = sum(route.requests for route in routes)
    rejected, errors = sum(route.rejected for route in routes), sum(route.errors for route in routes)
    analyze = next((route for route in routes if route.route == "/analyze"), None)
    traffic, invalid, failed, latency = st.columns(4)
    with traffic:
        kpi("requests", "Model requests", f"{requests:,}", "Since the API started", "good")
    with invalid:
        kpi("rejected", "Rejected requests", f"{rejected:,}", "Invalid input (HTTP 4xx)", "warning" if rejected else "good",
            "orange" if rejected else "gray")
    with failed:
        kpi("errors", "Server errors", f"{errors:,}", "HTTP 5xx", "danger" if errors else "good", "red" if errors else "gray")
    with latency:
        measured = analyze is not None and analyze.mean_ms is not None
        kpi("latency", "Mean analysis time", f"{analyze.mean_ms:.1f} ms" if measured else "No data", "/analyze route", "good")

    with card("routes", "Requests by route"):
        if requests:
            st.dataframe([{
                "Route": route.route, "Requests": route.requests, "Successful": route.requests - route.rejected - route.errors,
                "Rejected": route.rejected, "Server errors": route.errors, "Mean time (ms)": route.mean_ms,
            } for route in routes], hide_index=True, column_config={
                "Mean time (ms)": st.column_config.NumberColumn(format="%.1f"),
            })
        else:
            st.info("No model requests since the API started.")
        st.caption(
            "These counters restart with the API. Start the Compose monitoring profile for time series, alerts, and the "
            "Grafana dashboard on port 3000."
        )

if quality is not None:
    with card("quality", "Quality from recorded outcomes",
              f"{quality.labeled_predictions:,} of {quality.total_predictions:,} predictions have an outcome."):
        if quality.groups:
            st.dataframe([{
                "Model version": group.model_version or "Not registered", "Model run ID": short_id(group.model_run_id),
                "Feedback source": group.feedback_source, "Outcomes": group.observations, "Failures": group.failures,
                "Average Precision": group.metrics["average_precision"], "Precision": group.metrics["precision"],
                "Recall": group.metrics["recall"], "False alarms": group.metrics["false_positives"],
                "Status": "Evaluated" if group.status == "evaluated" else "Needs both outcomes",
            } for group in quality.groups], hide_index=True, column_config={
                name: st.column_config.NumberColumn(format="%.4f") for name in ("Average Precision", "Precision", "Recall")
            })
        else:
            st.info("Record outcomes in the prediction history to evaluate model quality.")
        st.page_link("views/history.py", label="Record an outcome", icon=":material/arrow_forward:")
