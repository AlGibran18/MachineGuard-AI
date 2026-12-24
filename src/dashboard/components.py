"""Shared layout elements for the dashboard pages."""

from contextlib import contextmanager
from datetime import datetime

import streamlit as st

from src.api.schemas import DeploymentResponse, FeedbackRequest, PredictionDetail, PredictionRecord
from src.dashboard import access, client as api
from src.dashboard.explanation import (
    METHODS, calculated_note, contribution_chart, contribution_table, leading_contributions,
)


FAMILIES = {"xgboost": "XGBoost", "logistic-regression": "Logistic Regression"}
LABEL_COLORS = {
    "Failure alert": "red", "Normal": "green", "Anomaly": "orange", "In range": "green", "Not checked": "gray",
    "Failure": "red", "No failure": "green", "Not recorded": "gray", "Alert and anomaly": "red", "Alert": "red",
}


SOURCES = {"manual": "Manual", "csv": "CSV file", "simulator": "Simulator", "api": "API"}


def page_header(title: str, caption: str) -> None:
    """Show the page title with the API state."""
    heading, state = st.columns([5, 2], vertical_alignment="center")
    with heading, st.container(gap="xxsmall"):
        st.title(title, anchor=False)
        st.caption(caption)
    with state, st.container(horizontal=True, horizontal_alignment="right"):
        if st.session_state.get("api_health"):
            st.badge("API online", icon=":material/check_circle:", color="green")
        else:
            st.badge("API offline", icon=":material/error:", color="red")
        st.badge("Synthetic AI4I data", color="gray")
    if st.session_state.get("api_error"):
        st.warning(st.session_state.api_error)


def require_api() -> None:
    """Stop a page that only reads API data when the API is unavailable."""
    if st.session_state.get("api_health") is None:
        st.stop()


@contextmanager
def card(name: str, title: str | None = None, caption: str | None = None, **options):
    container = st.container(border=True, key=f"card_{name}", **{"gap": "xsmall", **options})
    with container:
        if title:
            st.subheader(title, anchor=False)
        if caption:
            st.caption(caption)
        yield container


def kpi(name: str, label: str, value: str, note: str, tone: str = "neutral", color: str = "gray", icon: str | None = None) -> None:
    """Show one headline value. The badge repeats the state in words, so color is not the only signal."""
    with card(f"kpi_{tone}_{name}", height="stretch", gap="xxsmall"):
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


def source_label(item: PredictionRecord) -> str:
    return SOURCES.get(item.source, "Not recorded")


def simulated_notice(count: int, total: int, scope: str) -> None:
    """Keep simulated readings visible wherever they mix with other predictions."""
    if count:
        st.info(f"Simulated data: {count:,} of the {total:,} {scope} come from the sensor simulator.", icon=":material/science:")


def clear_selection() -> None:
    """Give selectable tables and charts new keys, so a closed dialog does not open again."""
    st.session_state.selection_round = st.session_state.get("selection_round", 0) + 1


def selection_key(name: str) -> str:
    return f"{name}_{st.session_state.get('selection_round', 0)}"


def label_column(*labels: str):
    return st.column_config.MultiselectColumn(options=labels, color=[LABEL_COLORS[label] for label in labels])


TABLE_COLUMNS = {
    "Failure score": st.column_config.NumberColumn(format="percent"),
    "Anomaly score": st.column_config.NumberColumn(format="%.4f"),
    "Decision": label_column("Failure alert", "Normal"),
    "Anomaly": label_column("Anomaly", "In range", "Not checked"),
    "Outcome": label_column("Failure", "No failure", "Not recorded"),
    "Reason": label_column("Alert and anomaly", "Alert", "Anomaly"),
}


def prediction_table(name: str, items: list[PredictionRecord], rows: list[dict], **options) -> str | None:
    """Show predictions with one selectable row and return the ID of the selected prediction."""
    event = st.dataframe(
        rows, hide_index=True, column_config=TABLE_COLUMNS, on_select="rerun", selection_mode="single-row",
        key=selection_key(name), placeholder="", **options,
    )
    selected = event.selection.rows
    return items[selected[0]].prediction_id if selected and selected[0] < len(items) else None


def recent_rows(items: list[PredictionRecord]) -> list[dict]:
    return [{
        "Time (UTC)": datetime.fromisoformat(item.predicted_at).strftime("%b %d, %H:%M"),
        "Failure score": item.failure_probability, "Decision": [decision_label(item)], "Anomaly": [anomaly_label(item)],
        "Outcome": [outcome_label(item)],
    } for item in items]


def feedback_form(client, prediction_id: str, simulated: bool = False) -> None:
    with st.form("outcome_feedback", border=False):
        condition, origin = st.columns(2)
        with condition:
            actual = st.radio("Actual machine condition", [0, 1], index=None, horizontal=True,
                              format_func=lambda value: "Failure" if value else "No failure")
        with origin:
            source = st.radio("Feedback source", ["demo"] if simulated else ["demo", "observed"], horizontal=True,
                              format_func=lambda value: "Demo / simulated outcome" if value == "demo" else "Observed outcome")
        saved = st.form_submit_button("Save feedback", type="primary")
    if not saved:
        return
    if actual is None:
        st.warning("Choose the actual machine condition.")
        return
    try:
        api.submit_feedback(client, prediction_id, FeedbackRequest(actual_failure=actual, feedback_source=source))
    except api.DashboardAPIError as error:
        st.error(str(error))
    else:
        st.session_state.feedback_saved = True
        clear_selection()
        st.rerun()


def show_prediction(detail: PredictionDetail) -> None:
    """Compare one stored prediction with its thresholds and show the readings that produced it."""
    with st.container(horizontal=True, gap="xsmall"):
        for label in (decision_label(detail), anomaly_label(detail)):
            st.badge(label, color=LABEL_COLORS[label])
        if detail.source == "simulator":
            st.badge("Simulated", icon=":material/science:", color="violet")
    readings, results = st.columns(2)
    with readings:
        st.markdown("**Readings**")
        st.table([
            {"Item": api.FIELD_LABELS[name], "Value": f"{value} {api.UNITS.get(name, '')}".strip()}
            for name, value in detail.readings.model_dump().items()
        ], border="horizontal", hide_index=True, hide_header=True)
    with results:
        st.markdown("**Results**")
        rows = {
            "Failure score": f"{detail.failure_probability:.2%}", "Alert threshold": f"{detail.decision_threshold:.2%}",
            "Anomaly score": "Not checked" if detail.anomaly_score is None else f"{detail.anomaly_score:.4f}",
            "Anomaly threshold": "Not recorded" if detail.anomaly_threshold is None else f"{detail.anomaly_threshold:.4f}",
            "Registry version": detail.model_version or "Not registered",
            "Detector version": detail.detector_version or "Not recorded",
            "Source": source_label(detail), **({"Machine": detail.machine_id} if detail.machine_id else {}),
        }
        st.table([{"Item": name, "Value": value} for name, value in rows.items()],
                 border="horizontal", hide_index=True, hide_header=True)


@st.dialog("Prediction details", width="large", on_dismiss=clear_selection)
def prediction_dialog(prediction_id: str) -> None:
    with api.create_client() as client:
        try:
            detail = api.prediction_detail(client, prediction_id)
        except api.DashboardAPIError as error:
            st.warning(str(error))
            return
        st.caption(f"{utc_time(detail.predicted_at)} UTC")
        show_prediction(detail)
        st.markdown("**Model explanation**")
        if detail.explanation is None:
            st.info(detail.explanation_error or "The explanation is unavailable.")
        else:
            st.markdown(f":small[{leading_contributions(detail.explanation)}]")
            st.altair_chart(contribution_chart(contribution_table(detail.explanation)), width="stretch")
            if note := calculated_note(detail.explanation):
                st.caption(note)
            st.caption(f"{METHODS[detail.explanation.method]}, recomputed by the model that made this prediction.")
        st.markdown("**Outcome**")
        if detail.actual_failure is None and not access.can_write():
            st.info("No outcome is recorded. Only the owner of this demo can add one.")
        elif detail.actual_failure is None:
            simulated = detail.source == "simulator"
            st.caption("Simulated readings accept only a demo outcome." if simulated else
                       "Record an outcome that was observed independently of the prediction.")
            feedback_form(client, prediction_id, simulated)
        else:
            label = outcome_label(detail)
            st.markdown(f":{LABEL_COLORS[label]}-badge[{label}] recorded {utc_time(detail.feedback_at)} UTC "
                        f"from the {detail.feedback_source} source")
        with st.expander("Identifiers"):
            for label, value in {"Prediction ID": detail.prediction_id, "Model run ID": detail.model_run_id,
                                 "Detector run ID": detail.detector_run_id}.items():
                st.caption(label)
                st.code(value or "Not recorded", language=None)


def open_selected(*prediction_ids: str | None) -> None:
    """Open the first selected prediction after the whole page has been drawn."""
    if selected := next((item for item in prediction_ids if item), None):
        prediction_dialog(selected)


def feedback_notice() -> None:
    if st.session_state.pop("feedback_saved", False):
        st.success("Feedback saved.")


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
        "App version": deployment.api_version,
        "Build commit": f"`{short_id(deployment.image_revision)}`" if deployment.image_revision else "Local source checkout",
    }
    st.table([{"Item": name, "Value": value} for name, value in rows.items()],
             border="horizontal", hide_index=True, hide_header=True)


def services_table(services: list[api.ServiceStatus]) -> None:
    st.table([{
        "Service": service.stage, "Purpose": service.purpose, "Status": f":{service.color}-badge[{service.status}]",
        "Model": f"`{short_id(service.model_run_id)}`" if service.model_run_id else "None", "Detail": service.detail,
    } for service in services], border="horizontal", hide_index=True)


def recent_activity(client, items: list[PredictionRecord] | None = None) -> str | None:
    """Show the latest predictions beside the deployed model and return a selected prediction ID."""
    selected = None
    left, right = st.columns([3, 2])
    with left, card("recent", "Recent predictions", "Select a row to open its details.", height="stretch"):
        try:
            latest = (api.prediction_history(client, 5, 0).items if items is None else items)[:5]
        except api.DashboardAPIError as error:
            st.warning(str(error))
        else:
            if latest:
                selected = prediction_table("recent", latest, recent_rows(latest))
            else:
                st.info("No predictions yet. Run an analysis to create the first one.")
        st.page_link("views/history.py", label="Open prediction history", icon=":material/arrow_forward:")
    with right, card("deployment", "Model and deployment", height="stretch"):
        try:
            deployment_summary(api.deployment(client))
        except api.DashboardAPIError as error:
            st.warning(str(error))
        st.page_link("views/registry.py", label="Open model registry", icon=":material/arrow_forward:")
    return selected
