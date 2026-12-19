"""Browser dashboard for single-observation MachineGuard predictions."""

import streamlit as st

from src.api.schemas import FeedbackRequest
from src.dashboard.client import (
    DashboardAPIError, check_health, create_client, predict, prediction_history, quality_report, submit_feedback,
)


st.set_page_config(page_title="MachineGuard AI", layout="wide")
st.title("MachineGuard AI")
st.caption("Failure prediction for a single observation from the synthetic AI4I benchmark.")

try:
    api_client = create_client()
except DashboardAPIError as error:
    st.error(str(error))
    st.stop()

with api_client as client:
    status, refresh = st.columns([3, 1], vertical_alignment="center")
    with status:
        try:
            health = check_health(client)
        except DashboardAPIError as error:
            st.warning(str(error))
        else:
            st.success("Prediction API ready")
            if health.model_version is not None:
                st.caption(f"Deployed registry model version {health.model_version}")
            saved = st.session_state.get("last_prediction")
            if saved and (saved.model_run_id, saved.model_version) != (health.model_run_id, health.model_version):
                st.session_state.pop("last_prediction", None)
    with refresh:
        st.button("Refresh API status")

    entry, result = st.columns([3, 2], gap="large")
    with entry, st.form("operating_readings"):
        st.subheader("Operating readings")
        st.caption("The form starts with a sample validation observation.")
        left, right = st.columns(2)
        with left:
            machine_type = st.selectbox("Product type", ["L", "M", "H"], index=1)
            air = st.number_input("Air temperature (K)", min_value=0.0, value=303.4, step=0.1)
            speed = st.number_input("Rotational speed (rpm)", min_value=1, value=1353, step=1)
        with right:
            wear = st.number_input("Tool wear (min)", min_value=0, value=192, step=1)
            process = st.number_input("Process temperature (K)", min_value=0.0, value=311.7, step=0.1)
            torque = st.number_input("Torque (Nm)", min_value=0.0, value=44.1, step=0.1)
        submitted = st.form_submit_button("Run prediction", type="primary")

    with result, st.container(border=True):
        st.subheader("Prediction")
        if submitted:
            st.session_state.pop("last_prediction", None)
            try:
                st.session_state.last_prediction = predict(client, {
                    "machine_type": machine_type,
                    "air_temperature_k": air,
                    "process_temperature_k": process,
                    "rotational_speed_rpm": speed,
                    "torque_nm": torque,
                    "tool_wear_min": wear,
                })
            except DashboardAPIError as error:
                st.error(str(error))

        prediction = st.session_state.get("last_prediction")
        if prediction is not None:
            if prediction.alert:
                st.warning("Failure alert")
            else:
                st.success("No failure alert")
            score, threshold = st.columns(2)
            score.metric("Failure score", f"{prediction.failure_probability:.4%}")
            threshold.metric("Alert threshold", f"{prediction.decision_threshold:.4%}")
            st.caption("Model run ID")
            st.code(prediction.model_run_id, language=None)
            if prediction.model_version is not None:
                st.caption(f"Registry model version {prediction.model_version}")
            if prediction.prediction_id is not None:
                st.caption(f"Prediction ID {prediction.prediction_id}")
        elif not submitted:
            st.info("Submit the readings to see a prediction.")

    st.subheader("Prediction history and feedback")
    if st.button("Load or refresh prediction history"):
        st.session_state.history_open = True
    if st.session_state.get("history_open"):
        page = st.number_input("History page", min_value=1, max_value=1_000_000, value=1, step=1)
        try:
            history = prediction_history(client, 20, (page - 1) * 20)
            quality = quality_report(client)
        except DashboardAPIError as error:
            st.warning(str(error))
        else:
            if st.session_state.pop("feedback_saved", False):
                st.success("Feedback saved.")
            st.caption(f"{history.total} predictions · {quality.labeled_predictions} labeled")
            if history.items:
                st.dataframe([{
                    "Prediction ID": item.prediction_id, "Predicted (UTC)": item.predicted_at,
                    "Product type": item.readings.machine_type, "Air temperature (K)": item.readings.air_temperature_k,
                    "Process temperature (K)": item.readings.process_temperature_k,
                    "Rotational speed (rpm)": item.readings.rotational_speed_rpm,
                    "Torque (Nm)": item.readings.torque_nm, "Tool wear (min)": item.readings.tool_wear_min,
                    "Model version": item.model_version, "Model run ID": item.model_run_id,
                    "Failure score": f"{item.failure_probability:.4%}", "Alert": item.alert,
                    "Actual failure": item.actual_failure, "Feedback source": item.feedback_source,
                } for item in history.items], hide_index=True)
                pending = {item.prediction_id: item for item in history.items if item.actual_failure is None}
                if pending:
                    with st.form("outcome_feedback"):
                        chosen = st.selectbox(
                            "Prediction to label", list(pending),
                            format_func=lambda item: f"{pending[item].predicted_at} · {item}",
                        )
                        actual = st.selectbox("Actual machine condition", [0, 1], index=None,
                                              format_func=lambda value: "Failure" if value else "No failure")
                        source = st.selectbox("Feedback source", ["demo", "observed"],
                                              format_func=lambda value: "Demo / simulated outcome" if value == "demo" else "Observed outcome")
                        saved = st.form_submit_button("Save feedback")
                    if saved:
                        if actual is None:
                            st.warning("Choose the actual machine condition.")
                        else:
                            try:
                                submit_feedback(client, chosen, FeedbackRequest(actual_failure=actual, feedback_source=source))
                            except DashboardAPIError as error:
                                st.error(str(error))
                            else:
                                st.session_state.feedback_saved = True
                                st.rerun()
            else:
                st.info("No predictions on this page.")

            st.subheader("Quality from labeled feedback")
            if quality.groups:
                st.dataframe([{
                    "Model version": group.model_version, "Model run ID": group.model_run_id,
                    "Feedback source": group.feedback_source, "Labeled": group.observations,
                    "Actual failures": group.failures, "Average Precision": group.metrics["average_precision"],
                    "Precision": group.metrics["precision"], "Recall": group.metrics["recall"],
                    "False alarms": group.metrics["false_positives"], "Status": group.status,
                } for group in quality.groups], hide_index=True)
            else:
                st.info("Record outcome feedback to evaluate model quality.")
