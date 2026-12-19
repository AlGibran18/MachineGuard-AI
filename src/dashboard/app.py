"""Browser dashboard for single-observation MachineGuard predictions."""

import streamlit as st

from src.dashboard.client import DashboardAPIError, check_health, create_client, predict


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
        elif not submitted:
            st.info("Submit the readings to see a prediction.")
