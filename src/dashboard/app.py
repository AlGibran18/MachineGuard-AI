"""Entry point of the MachineGuard dashboard with navigation and API status."""

from pathlib import Path

import streamlit as st

from src.dashboard import access, client as api
from src.dashboard.theme import ICON, LOGO, STYLES


VIEWS = Path(__file__).with_name("views")

st.set_page_config(page_title="MachineGuard AI", page_icon=":material/shield:", layout="wide")
st.html(STYLES)
st.logo(LOGO, icon_image=ICON, size="large")

page = st.navigation({
    "": [st.Page(VIEWS / "overview.py", title="Overview", icon=":material/home:", default=True)],
    "Operations": [
        st.Page(VIEWS / "analysis.py", title="Predictive Analysis", icon=":material/analytics:"),
        st.Page(VIEWS / "batch.py", title="Batch Analysis", icon=":material/table_view:"),
        st.Page(VIEWS / "machines.py", title="Live Machines", icon=":material/precision_manufacturing:"),
        st.Page(VIEWS / "history.py", title="Prediction History", icon=":material/history:"),
    ],
    "Models": [
        st.Page(VIEWS / "monitoring.py", title="Model Monitoring", icon=":material/monitoring:"),
        st.Page(VIEWS / "registry.py", title="Model Registry", icon=":material/deployed_code:"),
    ],
})

st.session_state.api_health = st.session_state.api_error = None
try:
    with api.create_client() as client:
        st.session_state.api_health = api.check_health(client)
except api.DashboardAPIError as error:
    st.session_state.api_error = str(error)

health = st.session_state.api_health
saved = st.session_state.get("last_analysis")
if saved and health and (saved.prediction.model_run_id, saved.prediction.model_version) != (
    health.model_run_id, health.model_version
):
    st.session_state.pop("last_analysis", None)

with st.sidebar:
    if health is None:
        st.caption(":material/error: Prediction API offline")
    else:
        st.caption(":material/check_circle: Prediction API ready")
        st.caption(f"Registry model version {health.model_version}" if health.model_version else "Unregistered benchmark model")
    st.button("Refresh", icon=":material/refresh:", width="stretch")
    access.show_account()

page.run()
