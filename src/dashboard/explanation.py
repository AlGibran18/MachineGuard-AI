"""Present feature contributions from the API as a chart and an equivalent table."""

import altair as alt
import pandas as pd

from src.api.schemas import Explanation
from src.dashboard.client import FIELD_LABELS


UNITS = {
    "air_temperature_k": "K", "process_temperature_k": "K", "rotational_speed_rpm": "rpm",
    "torque_nm": "Nm", "tool_wear_min": "min",
}
METHODS = {
    "exact_tree_shap": "Exact TreeSHAP on the XGBoost model",
    "linear_log_odds": "Coefficient contributions of the Logistic Regression model",
}
RAISES, LOWERS, NEUTRAL = "Raises the score", "Lowers the score", "No effect"
COLORS = {RAISES: "#D64545", LOWERS: "#0B8FA3"}


def contribution_table(explanation: Explanation) -> pd.DataFrame:
    """Keep the API order, which runs from the largest to the smallest absolute effect."""
    return pd.DataFrame([{
        "Input": FIELD_LABELS.get(item.feature, item.feature),
        "Reading": f"{item.value} {UNITS.get(item.feature, '')}".strip(),
        "Contribution (log-odds)": item.contribution,
        "Effect": RAISES if item.contribution > 0 else LOWERS if item.contribution < 0 else NEUTRAL,
    } for item in explanation.contributions])


def contribution_chart(table: pd.DataFrame) -> alt.LayerChart:
    """Draw signed bars from zero with a direct label for every contribution."""
    data = table.rename(columns={"Contribution (log-odds)": "contribution"})
    data["label"] = data["Input"] + " · " + data["Reading"]
    # The extra width leaves room for the value labels beside the longest bar on a phone.
    limit = float(data["contribution"].abs().max()) * 1.7 or 1.0
    base = alt.Chart(data).encode(
        x=alt.X("contribution:Q", title="Contribution (log-odds)", scale=alt.Scale(domain=[-limit, limit], nice=False),
                axis=alt.Axis(tickCount=5, gridColor="#E3EAEB")),
        y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=240, ticks=False, domain=False)),
        tooltip=[alt.Tooltip("Input:N"), alt.Tooltip("Reading:N"),
                 alt.Tooltip("contribution:Q", title="Contribution", format="+.4f"), alt.Tooltip("Effect:N")],
    )
    bars = base.mark_bar(size=16, cornerRadiusEnd=4).encode(color=alt.Color(
        "Effect:N", title=None, scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
        legend=alt.Legend(orient="top", direction="vertical"),
    ))
    zero = alt.Chart(pd.DataFrame({"zero": [0.0]})).mark_rule(color="#5B6F76").encode(x="zero:Q")
    labels = [
        base.transform_filter(condition).mark_text(align=align, dx=offset, color="#142C36").encode(
            text=alt.Text("contribution:Q", format="+.2f"))
        for condition, align, offset in (("datum.contribution >= 0", "left", 5), ("datum.contribution < 0", "right", -5))
    ]
    return alt.layer(bars, zero, *labels).properties(height=alt.Step(34))
