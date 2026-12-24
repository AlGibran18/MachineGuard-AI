"""Show the latest readings of the simulated machines."""

from datetime import datetime, timezone

import streamlit as st

from src.api.schemas import MachineStatus
from src.dashboard import access, client as api
from src.dashboard.components import LABEL_COLORS, anomaly_label, card, decision_label, kpi, page_header, require_api
from src.dashboard.trends import machine_chart


REFRESH_SECONDS = 5
# The simulator waits at most 5 seconds by default. A quiet minute means that it stopped or lost the API.
QUIET_SECONDS = 60
COLUMNS = 2


def age(machine: MachineStatus) -> float:
    return max(0.0, (datetime.now(timezone.utc) - datetime.fromisoformat(machine.latest.predicted_at)).total_seconds())


def describe_age(seconds: float) -> str:
    for size, unit in ((86400, "d"), (3600, "h"), (60, "min")):
        if seconds >= size:
            return f"{int(seconds // size)} {unit} ago"
    return f"{int(seconds)} s ago"


@st.cache_data(ttl=60, max_entries=100, show_spinner=False)
def chart_specification(prediction_id: str, _machine: MachineStatus) -> dict:
    """Build each chart once per reading and share it, because all viewers see the same machines."""
    return machine_chart(_machine).to_dict()


def show_machine(machine: MachineStatus, seconds: float) -> None:
    latest = machine.latest
    with card(f"machine_{machine.machine_id}", height="stretch"):
        name, state = st.columns([2, 3], vertical_alignment="center")
        with name:
            st.subheader(machine.machine_id, anchor=False)
        with state, st.container(horizontal=True, horizontal_alignment="right", gap="xxsmall"):
            for label in (decision_label(latest), anomaly_label(latest)):
                st.badge(label, color=LABEL_COLORS[label])
            if seconds > QUIET_SECONDS:
                st.badge("No new readings", icon=":material/pause_circle:", color="gray")
        score, readings = st.columns([1, 2], vertical_alignment="center")
        with score:
            st.metric("Failure score", f"{latest.failure_probability:.2%}")
        with readings:
            values = latest.readings
            st.caption(
                f"Air {values.air_temperature_k:.1f} K · Process {values.process_temperature_k:.1f} K  \n"
                f"{values.rotational_speed_rpm:,} rpm · {values.torque_nm:.1f} Nm · Tool wear {values.tool_wear_min} min  \n"
                f"Last reading {describe_age(seconds)}"
            )
        st.vega_lite_chart(spec=chart_specification(latest.prediction_id, machine), width="stretch")
        st.page_link("views/history.py", label="Open its predictions", icon=":material/arrow_forward:",
                     query_params={"machine": machine.machine_id})


@st.fragment(run_every=REFRESH_SECONDS)
def live_view() -> None:
    try:
        with api.create_client() as client:
            machines = api.machine_status(client)
    except api.DashboardAPIError as error:
        st.warning(str(error))
        return
    if not machines and access.is_public():
        st.info("The simulated machines are not running right now. Please come back later.")
        return
    if not machines:
        st.info("No simulated machine has sent readings yet. Start the simulator to see them here.")
        st.code("docker compose --profile simulator up --no-build --no-deps --detach simulator", language="bash")
        return
    ages = {machine.machine_id: age(machine) for machine in machines}
    active = [machine for machine in machines if ages[machine.machine_id] <= QUIET_SECONDS]
    alerts, anomalies = sum(item.latest.alert for item in active), sum(bool(item.latest.is_anomaly) for item in active)
    reporting, risk, unusual = st.columns(3, gap="small")
    with reporting:
        kpi("machines", "Machines reporting", f"{len(active)} of {len(machines)}", "Reading in the last minute",
            "good" if active else "warning", "gray")
    with risk:
        kpi("machine_alerts", "With a failure alert", f"{alerts}", "Reporting machines only",
            "danger" if alerts else "good", "red" if alerts else "gray")
    with unusual:
        kpi("machine_anomalies", "With an anomaly", f"{anomalies}", "Reporting machines only",
            "warning" if anomalies else "good", "orange" if anomalies else "gray")
    # The API orders machines by name, so a card keeps its place when a score changes.
    for start in range(0, len(machines), COLUMNS):
        for column, machine in zip(st.columns(COLUMNS), machines[start:start + COLUMNS]):
            with column:
                show_machine(machine, ages[machine.machine_id])
    st.caption(f"This view refreshes every {REFRESH_SECONDS} seconds. The dashed line is the alert threshold, and red triangles are alerts.")


page_header("Live Machines", "The latest failure score and recent trend of each virtual machine.")
st.info("Simulated data: these machines are virtual. Their readings come from the sensor simulator and have no recorded outcomes.",
        icon=":material/science:")
require_api()
live_view()
