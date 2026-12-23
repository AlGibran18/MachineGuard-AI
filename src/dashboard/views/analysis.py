"""Analyze one operating observation."""

import streamlit as st

from src.api.schemas import AnalysisResponse, Explanation
from src.dashboard import client as api
from src.dashboard.components import card, kpi, page_header, recent_activity
from src.dashboard.explanation import METHODS, contribution_chart, contribution_table


def show_results(result: AnalysisResponse) -> None:
    prediction, anomaly = result.prediction, result.anomaly
    score, threshold, unusual, reference = st.columns(4)
    with score:
        if prediction.alert:
            kpi("failure", "Failure score", f"{prediction.failure_probability:.2%}", "Failure alert", "danger", "red",
                ":material/warning:")
        else:
            kpi("failure", "Failure score", f"{prediction.failure_probability:.2%}", "No failure alert", "good", "green",
                ":material/check_circle:")
    with threshold:
        kpi("failure_threshold", "Alert threshold", f"{prediction.decision_threshold:.2%}", "Alert at or above")
    if anomaly is None:
        with unusual:
            st.info(result.anomaly_error or "The anomaly result is unavailable.")
        return
    with unusual:
        if anomaly.is_anomaly:
            kpi("anomaly", "Anomaly score", f"{anomaly.anomaly_score:.4f}", "Unusual readings", "warning", "orange",
                ":material/troubleshoot:")
        else:
            kpi("anomaly", "Anomaly score", f"{anomaly.anomaly_score:.4f}", "Within the reference range", "good", "green",
                ":material/check_circle:")
    with reference:
        kpi("anomaly_threshold", "Anomaly threshold", f"{anomaly.anomaly_threshold:.4f}", "Not a failure probability")


def show_explanation(explanation: Explanation | None, error: str | None) -> None:
    if explanation is None:
        st.info(error or "The explanation is unavailable.")
        return
    table = contribution_table(explanation)
    st.altair_chart(contribution_chart(table), width="stretch")
    st.caption("Contributions describe the model output. They do not identify the physical cause of a failure.")
    with st.expander("Contribution values"):
        st.dataframe(table, hide_index=True, column_config={
            "Contribution (log-odds)": st.column_config.NumberColumn(format="%+.4f"),
        })
        st.caption(
            f"{METHODS[explanation.method]}. The base value {explanation.base_margin:.4f} plus all contributions "
            f"equals the model output {explanation.raw_margin:.4f} in log-odds."
        )


def show_identity(result: AnalysisResponse) -> None:
    prediction, anomaly = result.prediction, result.anomaly
    with st.expander("Model details"):
        st.caption("Model run ID")
        st.code(prediction.model_run_id, language=None)
        if prediction.model_version is not None:
            st.caption(f"Registry model version {prediction.model_version}")
        if prediction.prediction_id is not None:
            st.caption(f"Prediction ID {prediction.prediction_id}")
        if anomaly is not None:
            st.caption(f"Anomaly detector {anomaly.detector_model} version {anomaly.detector_version}")
            st.code(anomaly.detector_run_id, language=None)


page_header("Predictive Analysis", "Inspect one set of operating readings and see what moved the failure score.")

results = st.container()
entry, details = st.columns([3, 5])
with entry, card("readings", "Operating readings", "The form starts with a sample validation observation.",
                 height="stretch") as readings:
    with st.form("operating_readings", border=False):
        left, right = st.columns(2)
        with left:
            machine_type = st.selectbox("Product type", ["L", "M", "H"], index=1)
            air = st.number_input("Air temperature (K)", min_value=0.0, value=303.4, step=0.1)
            speed = st.number_input("Rotational speed (rpm)", min_value=1, value=1353, step=1)
        with right:
            wear = st.number_input("Tool wear (min)", min_value=0, value=192, step=1)
            process = st.number_input("Process temperature (K)", min_value=0.0, value=311.7, step=0.1)
            torque = st.number_input("Torque (Nm)", min_value=0.0, value=44.1, step=0.1)
        submitted = st.form_submit_button("Run analysis", type="primary", icon=":material/play_arrow:", width="stretch")

failure = None
if submitted:
    st.session_state.pop("last_analysis", None)
    try:
        with details, st.spinner("Analyzing the readings"), api.create_client() as client:
            st.session_state.last_analysis = api.analyze(client, {
                "machine_type": machine_type, "air_temperature_k": air, "process_temperature_k": process,
                "rotational_speed_rpm": speed, "torque_nm": torque, "tool_wear_min": wear,
            })
    except api.DashboardAPIError as error:
        failure = str(error)

analysis = st.session_state.get("last_analysis")
if analysis is not None:
    with results:
        show_results(analysis)
    with readings:
        show_identity(analysis)
with details, card("explanation", "Model explanation", "Contribution of each reading to the failure score.", height="stretch"):
    if failure:
        st.error(failure)
    elif analysis is None:
        st.info("Run the analysis to see the failure score, anomaly check, and explanation.")
    else:
        show_explanation(analysis.explanation, analysis.explanation_error)

if st.session_state.get("api_health"):
    recent_activity()
