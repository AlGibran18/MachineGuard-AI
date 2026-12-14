"""Measure feature and score drift for a paired AI4I torque simulation."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from src.features.schema import CATEGORICAL_FEATURE, NUMERIC_FEATURES


TORQUE_COLUMN = "Torque [Nm]"
TORQUE_SHIFT_NM = 10.0
TRAINING = "training"
ORIGINAL = "validation_original"
SHIFTED = "validation_shifted"
COMPARISONS = {
    "training_to_original": (TRAINING, ORIGINAL),
    "training_to_shifted": (TRAINING, SHIFTED),
    "original_to_shifted": (ORIGINAL, SHIFTED),
}


def shift_torque(validation: pd.DataFrame) -> pd.DataFrame:
    """Copy the validation inputs with a fixed torque offset on every row."""
    return validation.assign(**{TORQUE_COLUMN: validation[TORQUE_COLUMN] + TORQUE_SHIFT_NM})


def total_variation(first: pd.Series, second: pd.Series) -> float:
    first_rates = first.value_counts(normalize=True)
    second_rates = second.value_counts(normalize=True)
    first_rates, second_rates = first_rates.align(second_rates, fill_value=0)
    return float((first_rates - second_rates).abs().sum() / 2)


def distribution_distances[Distribution](
    windows: dict[str, Distribution],
    measure: Callable[[Distribution, Distribution], float],
) -> dict[str, float]:
    return {
        comparison: float(measure(windows[first], windows[second]))
        for comparison, (first, second) in COMPARISONS.items()
    }


def feature_distances(windows: dict[str, pd.DataFrame]) -> dict[str, dict[str, object]]:
    categories = {name: inputs[CATEGORICAL_FEATURE] for name, inputs in windows.items()}
    return {
        CATEGORICAL_FEATURE: {
            "metric": "total_variation",
            "unit": "proportion",
            **distribution_distances(categories, total_variation),
        },
        **{
            column: {
                "metric": "wasserstein_1",
                "unit": column.split("[")[-1].rstrip("]"),
                **distribution_distances(
                    {name: inputs[column] for name, inputs in windows.items()}, wasserstein_distance
                ),
            }
            for column in NUMERIC_FEATURES
        },
    }


def summarize_scores(windows: dict[str, np.ndarray], threshold: float) -> dict[str, object]:
    return {
        "metric": "wasserstein_1",
        "unit": "probability",
        "decision_threshold": threshold,
        **distribution_distances(windows, wasserstein_distance),
        "windows": {
            name: {
                "mean_score": float(np.mean(scores, dtype=np.float64)),
                "alert_count": int(np.count_nonzero(scores >= threshold)),
            }
            for name, scores in windows.items()
        },
    }
