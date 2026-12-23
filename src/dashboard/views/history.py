"""Browse stored predictions and record their outcomes."""

import streamlit as st

from src.api.schemas import FeedbackRequest, PredictionRecord
from src.dashboard import client as api
from src.dashboard.components import anomaly_label, card, decision_label, outcome_label, page_header, require_api, utc_time


PAGE_SIZE = 20


def feedback_form(client, pending: dict[str, PredictionRecord]) -> None:
    with st.form("outcome_feedback", border=False):
        chosen = st.selectbox(
            "Prediction to label", list(pending),
            format_func=lambda item: f"{utc_time(pending[item].predicted_at)} · {pending[item].failure_probability:.2%} · {item[:8]}",
        )
        actual = st.selectbox("Actual machine condition", [0, 1], index=None,
                              format_func=lambda value: "Failure" if value else "No failure")
        source = st.selectbox("Feedback source", ["demo", "observed"],
                              format_func=lambda value: "Demo / simulated outcome" if value == "demo" else "Observed outcome")
        saved = st.form_submit_button("Save feedback", type="primary")
    if not saved:
        return
    if actual is None:
        st.warning("Choose the actual machine condition.")
        return
    try:
        api.submit_feedback(client, chosen, FeedbackRequest(actual_failure=actual, feedback_source=source))
    except api.DashboardAPIError as error:
        st.error(str(error))
    else:
        st.session_state.feedback_saved = True
        st.rerun()


page_header("Prediction History", "Stored predictions with their readings, anomaly results, and recorded outcomes.")
require_api()
if st.session_state.pop("feedback_saved", False):
    st.success("Feedback saved.")

with api.create_client() as client:
    with card("history", "Predictions"):
        controls, summary = st.columns([1, 4], vertical_alignment="bottom")
        with controls:
            page = st.number_input("History page", min_value=1, max_value=1_000_000, value=1, step=1)
        try:
            history = api.prediction_history(client, PAGE_SIZE, (page - 1) * PAGE_SIZE)
        except api.DashboardAPIError as error:
            st.warning(str(error))
            st.stop()
        with summary:
            st.caption(f"{history.total:,} predictions · {PAGE_SIZE} per page · newest first")
        if history.items:
            st.dataframe([{
                "Time (UTC)": utc_time(item.predicted_at), "Failure score": item.failure_probability,
                "Decision": decision_label(item), "Anomaly": anomaly_label(item), "Anomaly score": item.anomaly_score,
                "Outcome": outcome_label(item), "Feedback source": item.feedback_source,
                "Product type": item.readings.machine_type, "Air temperature (K)": item.readings.air_temperature_k,
                "Process temperature (K)": item.readings.process_temperature_k,
                "Rotational speed (rpm)": item.readings.rotational_speed_rpm, "Torque (Nm)": item.readings.torque_nm,
                "Tool wear (min)": item.readings.tool_wear_min, "Model version": item.model_version,
                "Model run ID": item.model_run_id, "Prediction ID": item.prediction_id,
            } for item in history.items], hide_index=True, column_config={
                "Failure score": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                "Anomaly score": st.column_config.NumberColumn(format="%.4f"),
            })
        else:
            st.info("No predictions on this page.")

    pending = {item.prediction_id: item for item in history.items if item.actual_failure is None}
    with card("feedback", "Record an outcome", "Use an outcome that was observed independently of the prediction."):
        if pending:
            feedback_form(client, pending)
        else:
            st.info("Every prediction on this page has an outcome." if history.items else "Run an analysis first.")
