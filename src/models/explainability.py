"""Compute and verify TreeSHAP contributions for a fitted XGBoost pipeline."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import DMatrix


MARGIN_RTOL = 1e-6
MARGIN_ATOL = 2e-5


@dataclass(frozen=True)
class TreeShap:
    contributions: pd.DataFrame
    base_values: np.ndarray
    margins: np.ndarray
    max_margin_error: float


def explain_margins(pipeline: Pipeline, inputs: pd.DataFrame) -> TreeShap:
    """Explain the binary model's log-odds on the fitted feature layout."""
    preprocessor = pipeline[:-1]
    feature_names = preprocessor.get_feature_names_out()
    matrix = DMatrix(preprocessor.transform(inputs), nthread=1)
    booster = pipeline[-1].get_booster()
    contributions = booster.predict(matrix, pred_contribs=True, approx_contribs=False)
    margins = booster.predict(matrix, output_margin=True)
    if contributions.shape != (len(inputs), len(feature_names) + 1) or margins.shape != (len(inputs),):
        raise ValueError("TreeSHAP contributions do not match the fitted feature layout.")

    reconstructed_margins = contributions.sum(axis=1, dtype=np.float64)
    if not np.isfinite(contributions).all() or not np.isfinite(margins).all() or not np.allclose(
        reconstructed_margins, margins, rtol=MARGIN_RTOL, atol=MARGIN_ATOL
    ):
        raise ValueError("TreeSHAP contributions do not reconstruct the XGBoost raw margins.")

    return TreeShap(
        contributions=pd.DataFrame(contributions[:, :-1], columns=feature_names, index=inputs.index),
        base_values=contributions[:, -1],
        margins=margins,
        max_margin_error=float(np.max(np.abs(reconstructed_margins - margins))),
    )


def select_example_positions(
    labels: pd.Series, probabilities: np.ndarray, threshold: float
) -> dict[str, int]:
    """Choose the closest score to the threshold in each outcome group."""
    failures = labels.eq(1).to_numpy()
    alerts = probabilities >= threshold
    distances = np.abs(probabilities - threshold)
    source_indices = labels.index.to_numpy()
    examples = {}
    for outcome, matches in (
        ("detected_failure", failures & alerts),
        ("alert_without_recorded_failure", ~failures & alerts),
        ("missed_failure", failures & ~alerts),
    ):
        positions = np.flatnonzero(matches)
        if positions.size == 0:
            raise ValueError(f"No validation example for {outcome.replace('_', ' ')}.")
        order = np.lexsort((source_indices[positions], distances[positions]))
        examples[outcome] = int(positions[order[0]])
    return examples
