"""Shared layout elements for the dashboard pages."""

from contextlib import contextmanager
from datetime import datetime

import streamlit as st

from src.api.schemas import DeploymentResponse, PredictionHistory, PredictionRecord
from src.dashboard import client as api


FAMILIES = {"xgboost": "XGBoost", "logistic-regression": "Logistic Regression"}


def page_header(title: str, caption: str) -> None:
    """Show the page title with the API state."""
    heading, state = st.columns([3, 1], vertical_alignment="center")
    with heading:
        st.title(title, anchor=False)
        st.caption(caption)
    with state, st.container(horizontal=True, horizontal_alignment="right"):
        if st.session_state.get("api_health"):
            st.badge("API online", icon=":material/check_circle:", color="green")
        else:
            st.badge("API offline", icon=":material/error:", color="red")
        st.badge("Synthetic data", color="gray")
    if st.session_state.get("api_error"):
        st.warning(st.session_state.api_error)


def require_api() -> None:
    """Stop a page that only reads API data when the API is unavailable."""
    if st.session_state.get("api_health") is None:
        st.stop()


@contextmanager
def card(name: str, title: str | None = None, caption: str | None = None, **options):
    container = st.container(border=True, key=f"card_{name}", **options)
    with container:
        if title:
            st.subheader(title, anchor=False)
        if caption:
            st.caption(caption)
        yield container


def kpi(name: str, label: str, value: str, note: str, tone: str = "neutral", color: str = "gray", icon: str | None = None) -> None:
    """Show one headline value. The badge repeats the state in words, so color is not the only signal."""
    with card(f"kpi_{tone}_{name}", height="stretch"):
        st.metric(label, value)
        st.badge(note, color=color, icon=icon)


def short_id(value: str | None) -> str:
    return value[:8] if value else "None"


def utc_time(value: str) -> str:
    return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M:%S")


def decision_label(item: PredictionRecord) -> str:
    return "Failure alert" if item.alert else "Normal"


def anomaly_label(item: PredictionRecord) -> str:
    return {None: "Not checked", True: "Anomaly", False: "In range"}[item.is_anomaly]


def outcome_label(item: PredictionRecord) -> str:
    return {None: "Not recorded", 1: "Failure", 0: "No failure"}[item.actual_failure]


def recent_predictions(history: PredictionHistory) -> None:
    if not history.items:
        st.info("No predictions yet. Run an analysis to create the first one.")
        return
    colors = {"Failure alert": "red", "Normal": "green", "Anomaly": "orange", "In range": "green", "Failure": "red",
              "No failure": "green"}

    def badge(label: str) -> str:
        return f":{colors.get(label, 'gray')}-badge[{label}]"

    st.table([{
        "Prediction": f"`{short_id(item.prediction_id)}`", "Time (UTC)": datetime.fromisoformat(item.predicted_at).strftime("%b %d, %H:%M"),
        "Failure score": f"{item.failure_probability:.2%}", "Decision": badge(decision_label(item)),
        "Anomaly": badge(anomaly_label(item)), "Outcome": badge(outcome_label(item)),
    } for item in history.items], border="horizontal", hide_index=True)


def deployment_summary(deployment: DeploymentResponse) -> None:
    model, registry = deployment.model, deployment.registry
    if registry is None:
        champion = ":orange-badge[Registry unavailable]"
    elif registry.champion is None:
        champion = ":gray-badge[No champion registered]"
    elif registry.champion == model.version:
        champion = ":green-badge[Yes]"
    else:
        champion = f":orange-badge[No, version {registry.champion}]"
    rows = {
        "Model": FAMILIES.get(model.model_family, model.model_family or "Unknown"),
        "Run ID": f"`{short_id(model.run_id)}`",
        "Registry version": model.version or "Not registered",
        "Serves the champion": champion,
        "Anomaly detector": f"Version {deployment.detector.version}" if deployment.detector else ":orange-badge[Unavailable]",
        "Release": f"{deployment.api_version} (`{short_id(deployment.image_revision)}`)"
        if deployment.image_revision else deployment.api_version,
    }
    st.table([{"Item": name, "Value": value} for name, value in rows.items()],
             border="horizontal", hide_index=True, hide_header=True)


def recent_activity() -> None:
    """Show the latest predictions beside the deployed model."""
    left, right = st.columns([5, 3])
    with api.create_client() as client:
        with left, card("recent", "Recent predictions", height="stretch"):
            try:
                recent_predictions(api.prediction_history(client, 5, 0))
            except api.DashboardAPIError as error:
                st.warning(str(error))
            st.page_link("views/history.py", label="Open prediction history", icon=":material/arrow_forward:")
        with right, card("deployment", "Model and deployment", height="stretch"):
            try:
                deployment_summary(api.deployment(client))
            except api.DashboardAPIError as error:
                st.warning(str(error))
            st.page_link("views/registry.py", label="Open model registry", icon=":material/arrow_forward:")
