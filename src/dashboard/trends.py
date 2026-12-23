"""Chart recent failure scores from the prediction history."""

import altair as alt
import pandas as pd

from src.api.schemas import PredictionRecord


ALERT, NORMAL = "Failure alert", "Normal"


def score_table(items: list[PredictionRecord]) -> pd.DataFrame:
    """Order the newest-first history from the oldest to the newest prediction."""
    return pd.DataFrame([{
        "Sequence": index, "Time (UTC)": item.predicted_at[:19].replace("T", " "),
        "Failure score": item.failure_probability, "Threshold": item.decision_threshold,
        "Decision": ALERT if item.alert else NORMAL,
    } for index, item in enumerate(reversed(items), start=1)])


def score_chart(table: pd.DataFrame) -> alt.LayerChart:
    base = alt.Chart(table).encode(x=alt.X(
        "Sequence:Q", title="Prediction, oldest to newest",
        scale=alt.Scale(domain=[0.5, len(table) + 0.5], nice=False), axis=alt.Axis(tickMinStep=1, format="d", grid=False),
    ))
    line = base.mark_line(color="#9BB0B9", strokeWidth=1.5).encode(y=alt.Y("Failure score:Q"))
    points = base.mark_point(filled=True, size=70, opacity=1).encode(
        y=alt.Y("Failure score:Q", title="Failure score", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%", tickCount=5, gridColor="#E3EAEB")),
        color=alt.Color("Decision:N", title=None, scale=alt.Scale(domain=[ALERT, NORMAL], range=["#D64545", "#0B8FA3"]),
                        legend=alt.Legend(orient="top")),
        shape=alt.Shape("Decision:N", title=None, scale=alt.Scale(domain=[ALERT, NORMAL], range=["triangle-up", "circle"])),
        tooltip=["Time (UTC):N", alt.Tooltip("Failure score:Q", format=".2%"), alt.Tooltip("Threshold:Q", format=".2%"),
                 "Decision:N"],
    )
    threshold = base.mark_line(color="#5B6F76", strokeDash=[5, 4], strokeWidth=1.5).encode(y="Threshold:Q")
    return alt.layer(line, threshold, points).properties(height=260)
