"""Present feature contributions from the API as a chart and an equivalent table."""

import altair as alt
import pandas as pd

from src.api.schemas import Explanation, FeatureContribution
from src.dashboard.client import CALCULATED_LABELS, FIELD_LABELS, UNITS


METHODS = {
    "exact_tree_shap": "Exact TreeSHAP on the XGBoost model",
    "linear_log_odds": "Coefficient contributions of the Logistic Regression model",
}
RAISES, LOWERS, NEUTRAL = "Raises the score", "Lowers the score", "No effect"
COLORS = {RAISES: "#D64545", LOWERS: "#0B8FA3"}


def describe(item: FeatureContribution) -> tuple[str, str]:
    """Return the label and the value with its unit. Large calculated values have no useful decimals."""
    label = {**FIELD_LABELS, **CALCULATED_LABELS}.get(item.feature, item.feature)
    value = item.value
    if item.feature in CALCULATED_LABELS:
        value = f"{value:,.0f}" if abs(value) >= 100 else f"{value:.1f}"
    return label, f"{value} {UNITS.get(item.feature, '')}".strip()


def calculated_note(explanation: Explanation) -> str | None:
    """Explain values in the chart that the user did not enter."""
    labels = [CALCULATED_LABELS[item.feature] for item in explanation.contributions if item.feature in CALCULATED_LABELS]
    if not labels:
        return None
    return f"Calculated from the six readings: {', '.join(sorted(labels)).lower()}."


def contribution_table(explanation: Explanation) -> pd.DataFrame:
    """Keep the API order, which runs from the largest to the smallest absolute effect."""
    return pd.DataFrame([{
        "Input": describe(item)[0],
        "Reading": describe(item)[1],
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
    bars = base.mark_bar(size=15, cornerRadiusEnd=4).encode(color=alt.Color(
        "Effect:N", title=None, scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
        # The first word is enough beside the axis title, and the full phrase does not fit on a phone.
        legend=alt.Legend(orient="top", labelExpr="split(datum.label, ' ')[0]"),
    ))
    zero = alt.Chart(pd.DataFrame({"zero": [0.0]})).mark_rule(color="#5B6F76").encode(x="zero:Q")
    labels = [
        base.transform_filter(condition).mark_text(align=align, dx=offset, color="#142C36").encode(
            text=alt.Text("contribution:Q", format="+.2f"))
        for condition, align, offset in (("datum.contribution >= 0", "left", 5), ("datum.contribution < 0", "right", -5))
    ]
    return alt.layer(bars, zero, *labels).properties(height=alt.Step(27))


def leading_contributions(explanation: Explanation, count: int = 3) -> str:
    """Name the readings with the largest effects and their share of all absolute contributions."""
    total = sum(abs(item.contribution) for item in explanation.contributions)
    leading = [item for item in explanation.contributions[:count] if item.contribution]
    if not leading:
        return "No reading moved the score away from the base value."
    effects = "; ".join(
        f"**{describe(item)[0]}** ({describe(item)[1]}) {'raises' if item.contribution > 0 else 'lowers'} it "
        f"by {abs(item.contribution):.2f}" for item in leading
    )
    share = sum(abs(item.contribution) for item in leading) / total
    return f"Largest effects on the score: {effects}. Together they make up {share:.0%} of all contributions (log-odds)."
