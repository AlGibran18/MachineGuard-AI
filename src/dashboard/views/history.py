"""Find stored predictions, open their details, and record outcomes."""

from datetime import date

import streamlit as st

from src.dashboard import client as api
from src.dashboard.components import (
    anomaly_label, card, decision_label, feedback_notice, open_selected, outcome_label, page_header, prediction_table,
    require_api, utc_time,
)


PAGE_SIZE = 20
OUTCOMES = {"all": "All", "missing": "Needs an outcome", "failure": "Failure", "no_failure": "No failure"}
DECISIONS = {None: "All decisions", True: "Failure alert", False: "Normal"}
ANOMALIES = {None: "All results", "flagged": "Anomaly", "in_range": "In range", "not_checked": "Not checked"}


def choose_filters() -> dict:
    requested = st.query_params.get("outcome")
    outcome_choice, decision_choice, anomaly_choice, date_choice = st.columns([9, 4, 4, 6], vertical_alignment="bottom")
    with outcome_choice:
        outcome = st.segmented_control("Outcome", list(OUTCOMES), format_func=OUTCOMES.get, required=True,
                                       default=requested if requested in OUTCOMES else "all", key="filter_outcome")
    with decision_choice:
        alert = st.selectbox("Decision", list(DECISIONS), format_func=DECISIONS.get)
    with anomaly_choice:
        anomaly = st.selectbox("Anomaly result", list(ANOMALIES), format_func=ANOMALIES.get)
    with date_choice:
        days = st.date_input("Date range (UTC)", value=(), min_value=date(2020, 1, 1), format="YYYY-MM-DD")
    first, last = (*days, None, None)[:2]
    return {"outcome": None if outcome == "all" else outcome, "alert": alert, "anomaly": anomaly, "date_from": first, "date_to": last or first}


page_header("Prediction History", "Find a stored prediction, open its details, and record its outcome.")
require_api()
feedback_notice()

with api.create_client() as client, card("history"):
    filters = choose_filters()
    active = {name: value for name, value in filters.items() if value is not None}
    # A new filter starts on its first page.
    page_key = "page_" + "_".join(f"{name}-{value}" for name, value in active.items())
    page = st.session_state.get(page_key, 1)
    try:
        history = api.prediction_history(client, PAGE_SIZE, (page - 1) * PAGE_SIZE, active)
        if not history.items and history.total:
            # Recording an outcome can empty the last page of a filtered list.
            page = st.session_state[page_key] = -(-history.total // PAGE_SIZE)
            history = api.prediction_history(client, PAGE_SIZE, (page - 1) * PAGE_SIZE, active)
        quality = api.quality_report(client)
    except api.DashboardAPIError as error:
        st.warning(str(error))
        st.stop()
    st.caption(
        f"{history.total:,} matching predictions, newest first · {quality.unlabeled_predictions:,} of "
        f"{quality.total_predictions:,} stored predictions need an outcome. Select a row to open its details."
    )
    selected = None
    if history.items:
        selected = prediction_table("history", history.items, [{
            "Time (UTC)": utc_time(item.predicted_at), "Failure score": item.failure_probability,
            "Decision": [decision_label(item)], "Anomaly": [anomaly_label(item)], "Anomaly score": item.anomaly_score,
            "Outcome": [outcome_label(item)], "Product type": item.readings.machine_type,
            "Air temperature (K)": item.readings.air_temperature_k,
            "Process temperature (K)": item.readings.process_temperature_k,
            "Rotational speed (rpm)": item.readings.rotational_speed_rpm, "Torque (Nm)": item.readings.torque_nm,
            "Tool wear (min)": item.readings.tool_wear_min, "Feedback source": item.feedback_source,
            "Model version": item.model_version, "Model run ID": item.model_run_id, "Prediction ID": item.prediction_id,
        } for item in history.items])
    else:
        st.info("No prediction matches these filters." if active else "No predictions yet. Run an analysis to create the first one.")
    if history.total > PAGE_SIZE:
        st.pagination(-(-history.total // PAGE_SIZE), key=page_key)

open_selected(selected)
