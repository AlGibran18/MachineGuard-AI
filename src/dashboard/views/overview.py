"""Summarize recent predictions, open investigations, and the deployed model."""

import streamlit as st

from src.api.schemas import PredictionRecord
from src.dashboard import client as api
from src.dashboard.components import (
    card, feedback_notice, kpi, open_selected, page_header, prediction_table, recent_activity, require_api, selection_key, short_id,
    simulated_notice,
)
from src.dashboard.trends import score_chart, score_table


RECENT = 100
SHOWN = 6
REASONS = {(True, True): "Alert and anomaly", (True, False): "Alert", (False, True): "Anomaly"}


def investigations(items: list[PredictionRecord]) -> list[tuple[str, PredictionRecord]]:
    """Rank flagged predictions without an outcome by reason, then by failure score."""
    flagged = [(REASONS[item.alert, bool(item.is_anomaly)], item) for item in items
               if item.actual_failure is None and (item.alert or item.is_anomaly)]
    order = list(REASONS.values())
    return sorted(flagged, key=lambda entry: (order.index(entry[0]), -entry[1].failure_probability))


page_header("Overview", "Failure predictions and anomalies that need attention, and the model that made them.")
require_api()
feedback_notice()

with api.create_client() as client:
    try:
        history = api.prediction_history(client, RECENT, 0)
    except api.DashboardAPIError as error:
        st.warning(str(error))
        st.stop()

    items = history.items
    simulated_notice(sum(item.source == "simulator" for item in items), len(items), "predictions in view")
    count, alerts = len(items), sum(item.alert for item in items)
    checked = sum(item.is_anomaly is not None for item in items)
    anomalies = sum(bool(item.is_anomaly) for item in items)
    labeled = sum(item.actual_failure is not None for item in items)
    total, risk, unusual, outcomes = st.columns(4, gap="small")
    with total:
        kpi("total", "Predictions in view", f"{count:,}", f"Newest of {history.total:,} stored", "good")
    with risk:
        kpi("alerts", "Failure alerts", f"{alerts:,}", f"{alerts / count:.0%} of {count} in view" if count else "No predictions",
            "danger" if alerts else "good", "red" if alerts else "gray")
    with unusual:
        kpi("anomalies", "Anomalies", f"{anomalies:,}",
            f"{anomalies / checked:.0%} of {checked} checked" if checked else "None checked",
            "warning" if anomalies else "good", "orange" if anomalies else "gray")
    with outcomes:
        kpi("labeled", "Outcomes recorded", f"{labeled:,}", f"{count - labeled:,} in view without one", "good")

    picked = queued = None
    trend, queue = st.columns([3, 2])
    with trend, card("trend", "Failure score of recent predictions",
                     "The dashed line is the alert threshold. Amber rings mark anomalies. Select a point to open its details.",
                     height="stretch"):
        if items:
            event = st.altair_chart(score_chart(score_table(items)), width="stretch", on_select="rerun",
                                    selection_mode="picked", key=selection_key("scores"))
            points = event.selection.get("picked") or []
            picked = points[0].get("Prediction ID") if points else None
        else:
            st.info("No predictions yet. Run an analysis to create the first one.")
            st.page_link("views/analysis.py", label="Run an analysis", icon=":material/arrow_forward:")
    with queue, card("queue", "Investigate first", "Flagged predictions in view without an outcome.", height="stretch"):
        ranked = investigations(items)
        if ranked:
            queued = prediction_table("queue", [item for _, item in ranked[:SHOWN]], [{
                "Reason": [reason], "Failure score": item.failure_probability, "Prediction": short_id(item.prediction_id),
            } for reason, item in ranked[:SHOWN]])
            st.caption(f"Showing {min(SHOWN, len(ranked))} of {len(ranked)}. Alerts with an anomaly come first, then the highest scores.")
        else:
            st.success("No flagged prediction is waiting for an outcome." if items else "Nothing to investigate yet.")
        st.page_link("views/history.py", label="Find predictions without an outcome", icon=":material/arrow_forward:",
                     query_params={"outcome": "missing"})

    recent = recent_activity(client, items)

open_selected(picked, queued, recent)
