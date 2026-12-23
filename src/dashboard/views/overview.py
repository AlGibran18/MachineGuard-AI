"""Summarize recent predictions and the deployed model."""

import streamlit as st

from src.dashboard import client as api
from src.dashboard.components import card, kpi, page_header, recent_activity, require_api
from src.dashboard.trends import score_chart, score_table


RECENT = 100

page_header("Overview", "Current state of failure prediction and anomaly detection for the AI4I benchmark.")
require_api()

try:
    with api.create_client() as client:
        history, quality = api.prediction_history(client, RECENT, 0), api.quality_report(client)
except api.DashboardAPIError as error:
    st.warning(str(error))
    st.stop()

items = history.items
alerts, checked = sum(item.alert for item in items), [item for item in items if item.is_anomaly is not None]
anomalies = sum(item.is_anomaly for item in checked)
scope = f"Last {len(items)} predictions"
total, risk, unusual, labeled = st.columns(4)
with total:
    kpi("total", "Predictions stored", f"{history.total:,}", "Prediction history", "good")
with risk:
    kpi("alerts", "Failure alerts", str(alerts), scope, "danger" if alerts else "good", "red" if alerts else "gray")
with unusual:
    kpi("anomalies", "Anomalies flagged", str(anomalies), f"{len(checked)} checked in the last {len(items)}",
        "warning" if anomalies else "good", "orange" if anomalies else "gray")
with labeled:
    kpi("labeled", "Outcomes recorded", f"{quality.labeled_predictions:,}", f"{quality.unlabeled_predictions:,} without an outcome",
        "good")

with card("trend", "Failure score of recent predictions", "The dashed line is the alert threshold at the time of each prediction."):
    if items:
        st.altair_chart(score_chart(score_table(items)), width="stretch")
    else:
        st.info("No predictions yet. Run an analysis to create the first one.")
    st.page_link("views/analysis.py", label="Run an analysis", icon=":material/arrow_forward:")

recent_activity()
