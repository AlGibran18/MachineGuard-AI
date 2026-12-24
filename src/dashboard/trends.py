"""Chart failure scores, drift, and API traffic."""

from datetime import datetime

import altair as alt
import pandas as pd

from src.api.schemas import DriftReport, MachineStatus, PredictionRecord
from src.dashboard.client import FIELD_LABELS, UNITS, TrafficHistory


ALERT, NORMAL = "Failure alert", "Normal"
GRID, MUTED = "#E3EAEB", "#5B6F76"
WITHIN, ABOVE = "Within limit", "Above limit"
RESPONSES = {"Successful": "#0B8FA3", "Rejected": "#C77700", "Server error": "#D64545"}


def score_table(items: list[PredictionRecord]) -> pd.DataFrame:
    """Order the newest-first history from the oldest to the newest prediction."""
    return pd.DataFrame([{
        "Sequence": index, "Time (UTC)": item.predicted_at[:19].replace("T", " "),
        "Failure score": item.failure_probability, "Threshold": item.decision_threshold,
        "Decision": ALERT if item.alert else NORMAL,
        "Anomaly": {None: "Not checked", True: "Anomaly", False: "In range"}[item.is_anomaly],
        "Prediction ID": item.prediction_id,
    } for index, item in enumerate(reversed(items), start=1)])


def score_chart(table: pd.DataFrame) -> alt.LayerChart:
    """Draw separate points, because consecutive predictions do not have to describe the same machine."""
    base = alt.Chart(table).encode(x=alt.X(
        "Sequence:Q", title="Prediction, oldest to newest",
        scale=alt.Scale(domain=[0.5, len(table) + 0.5], nice=False), axis=alt.Axis(tickMinStep=1, format="d", grid=False),
    ))
    score = alt.Y("Failure score:Q", title="Failure score", scale=alt.Scale(domain=[0, 1.04], nice=False),
                  axis=alt.Axis(format=".0%", values=[0, .2, .4, .6, .8, 1], gridColor=GRID))
    threshold = base.mark_line(color=MUTED, strokeDash=[5, 4], strokeWidth=1.5).encode(y="Threshold:Q")
    anomalies = base.transform_filter("datum.Anomaly === 'Anomaly'").mark_point(
        size=190, color="#C77700", strokeWidth=2, filled=False).encode(y=score)
    points = base.mark_point(filled=True, size=75, opacity=1, cursor="pointer").encode(
        y=score,
        color=alt.Color("Decision:N", title=None, scale=alt.Scale(domain=[ALERT, NORMAL], range=["#D64545", "#0B8FA3"]),
                        legend=alt.Legend(orient="top")),
        shape=alt.Shape("Decision:N", title=None, scale=alt.Scale(domain=[ALERT, NORMAL], range=["triangle-up", "circle"])),
        tooltip=["Time (UTC):N", alt.Tooltip("Failure score:Q", format=".2%"), alt.Tooltip("Threshold:Q", format=".2%"),
                 "Decision:N", "Anomaly:N"],
    ).add_params(alt.selection_point(name="picked", fields=["Prediction ID"], empty=False))
    return alt.layer(threshold, anomalies, points).properties(height=310)


def machine_chart(machine: MachineStatus) -> alt.LayerChart:
    """Connect the scores of one machine. All readings describe the same machine, so a line is meaningful."""
    table = pd.DataFrame([{
        "Time": datetime.fromisoformat(point.predicted_at), "Failure score": point.failure_probability,
        "Decision": ALERT if point.alert else NORMAL,
        "Anomaly": {None: "Not checked", True: "Anomaly", False: "In range"}[point.is_anomaly],
    } for point in machine.trend])
    base = alt.Chart(table).encode(
        x=alt.X("Time:T", title=None, scale=alt.Scale(type="utc"), axis=alt.Axis(format="%H:%M:%S", tickCount=4, grid=False)),
        y=alt.Y("Failure score:Q", title=None, scale=alt.Scale(domain=[0, 1.04], nice=False),
                axis=alt.Axis(format=".0%", values=[0, .5, 1], gridColor=GRID)),
        tooltip=[alt.Tooltip("Time:T", title="Time (UTC)", format="%H:%M:%S"), alt.Tooltip("Failure score:Q", format=".2%"),
                 "Decision:N", "Anomaly:N"],
    )
    threshold = alt.Chart(pd.DataFrame({"threshold": [machine.latest.decision_threshold]})).mark_rule(
        color=MUTED, strokeDash=[5, 4], strokeWidth=1.5).encode(y="threshold:Q")
    points = base.mark_point(filled=True, size=38, opacity=1).encode(
        color=alt.Color("Decision:N", legend=None, scale=alt.Scale(domain=[ALERT, NORMAL], range=["#D64545", "#0B8FA3"])),
        shape=alt.Shape("Decision:N", legend=None, scale=alt.Scale(domain=[ALERT, NORMAL], range=["triangle-up", "circle"])))
    return alt.layer(threshold, base.mark_line(color="#0B8FA3", strokeWidth=1.5), points).properties(height=130)


def drift_table(report: DriftReport) -> pd.DataFrame:
    return pd.DataFrame([{
        "Input": FIELD_LABELS.get(item.feature, "Failure score"), "Distance": item.distance, "Sampling limit": item.sampling_limit,
        "Unit": "proportion" if item.metric == "total_variation" else UNITS.get(item.feature, "probability"),
        "Ratio": item.distance / item.sampling_limit if item.sampling_limit else 0.0,
        "Status": ABOVE if item.exceeds_limit else WITHIN,
    } for item in report.features])


def drift_chart(table: pd.DataFrame) -> alt.LayerChart:
    """Show each distance relative to its own limit, so different units share one axis."""
    limit = max(float(table["Ratio"].max()) * 1.18, 1.5)
    base = alt.Chart(table).encode(
        x=alt.X("Ratio:Q", title="Distance ÷ sampling limit",
                scale=alt.Scale(domain=[0, limit], nice=False), axis=alt.Axis(tickCount=5, gridColor=GRID)),
        y=alt.Y("Input:N", sort=None, title=None, axis=alt.Axis(ticks=False, domain=False, labelLimit=200)),
        tooltip=["Input:N", alt.Tooltip("Distance:Q", format=".4f"), alt.Tooltip("Sampling limit:Q", format=".4f"), "Unit:N",
                 "Status:N"],
    )
    bars = base.mark_bar(size=15, cornerRadiusEnd=4).encode(color=alt.Color(
        "Status:N", title=None, scale=alt.Scale(domain=[WITHIN, ABOVE], range=["#0B8FA3", "#C77700"]),
        legend=alt.Legend(orient="top"),
    ))
    rule = alt.Chart(pd.DataFrame({"limit": [1.0]})).mark_rule(color=MUTED, strokeDash=[5, 4], strokeWidth=1.5).encode(x="limit:Q")
    labels = base.mark_text(align="left", dx=5, color="#142C36").encode(text=alt.Text("Ratio:Q", format=".2f"))
    return alt.layer(bars, rule, labels).properties(height=alt.Step(26))


def hour_axis(history: TrafficHistory) -> alt.X:
    """Show the complete hour, so quiet periods stay visible."""
    def moment(value: datetime) -> alt.DateTime:
        return alt.DateTime(year=value.year, month=value.month, date=value.day, hours=value.hour, minutes=value.minute, utc=True)

    return alt.X("Time (UTC):T", title="Time (UTC)", axis=alt.Axis(format="%H:%M", grid=False, tickCount=6),
                 scale=alt.Scale(type="utc", domain=[moment(history.start), moment(history.end)]))


def request_chart(history: TrafficHistory) -> alt.Chart:
    table = pd.DataFrame(history.requests)
    table["Response"] = table["Status"].map(
        lambda status: "Server error" if status.startswith("5") else "Rejected" if status.startswith("4") else "Successful")
    table = table.groupby(["Time (UTC)", "Response"], as_index=False)["Requests"].sum()
    return alt.Chart(table).mark_bar(size=5, clip=True).encode(
        x=hour_axis(history),
        y=alt.Y("Requests:Q", title="Requests per minute", axis=alt.Axis(tickCount=4, gridColor=GRID, tickMinStep=1)),
        color=alt.Color("Response:N", title=None, scale=alt.Scale(domain=list(RESPONSES), range=list(RESPONSES.values())),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("Time (UTC):T", format="%H:%M"), "Response:N", alt.Tooltip("Requests:Q", format=".0f")],
    ).properties(height=230)


def latency_chart(history: TrafficHistory) -> alt.Chart:
    return alt.Chart(pd.DataFrame(history.latency)).mark_line(
        color="#0B8FA3", strokeWidth=2, clip=True, point=alt.OverlayMarkDef(size=30, color="#0B8FA3"),
    ).encode(
        x=hour_axis(history),
        y=alt.Y("p95 (ms):Q", title="p95 latency (ms)", scale=alt.Scale(zero=True), axis=alt.Axis(tickCount=4, gridColor=GRID)),
        tooltip=[alt.Tooltip("Time (UTC):T", format="%H:%M"), alt.Tooltip("p95 (ms):Q", format=".1f")],
    ).properties(height=230)
