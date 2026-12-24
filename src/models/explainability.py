"""Compute and verify additive explanations for the supported classifier pipelines."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import DMatrix, XGBClassifier

from src.features.physics import PHYSICAL_FEATURES
from src.features.schema import CATEGORICAL_FEATURE, FEATURE_COLUMNS
from src.models.margins import MARGIN_ATOL, MARGIN_RTOL, matches_score, reconstructs_margin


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


@dataclass(frozen=True)
class LocalExplanation:
    method: str
    model_family: str
    base_margin: float
    raw_margin: float
    contributions: dict[str, float]
    encoded_contributions: dict[str, float]


def explain_linear(pipeline: Pipeline, inputs: pd.DataFrame) -> tuple[pd.Series, float, float]:
    """Split Logistic Regression log-odds into coefficient times transformed value."""
    preprocessor, classifier = pipeline[:-1], pipeline[-1]
    transformed = np.asarray(preprocessor.transform(inputs), dtype=np.float64)
    contributions = pd.Series(transformed[0] * classifier.coef_[0], index=preprocessor.get_feature_names_out())
    return contributions, float(classifier.intercept_[0]), float(pipeline.decision_function(inputs)[0])


def explain_observation(pipeline: Pipeline, inputs: pd.DataFrame, probability: float) -> LocalExplanation:
    """Explain one served score and check that the explanation reproduces it."""
    if len(inputs) != 1:
        raise ValueError("Provide exactly one observation to explain.")
    classifier = pipeline[-1]
    if isinstance(classifier, XGBClassifier):
        method, family = "exact_tree_shap", "xgboost"
        result = explain_margins(pipeline, inputs)
        encoded = result.contributions.iloc[0].astype(np.float64)
        base, margin = float(result.base_values[0]), float(result.margins[0])
    elif isinstance(classifier, LogisticRegression):
        method, family = "linear_log_odds", "logistic-regression"
        encoded, base, margin = explain_linear(pipeline, inputs)
    else:
        raise ValueError("Explanations support XGBoost and Logistic Regression classifiers.")

    if not reconstructs_margin(base, encoded, margin):
        raise ValueError("The contributions do not reconstruct the model margin.")
    if not matches_score(margin, probability):
        raise ValueError("The explained margin does not match the served failure score.")

    # One-hot columns are named Type_<level>. Their sum is the contribution of the machine type.
    prefix = f"{CATEGORICAL_FEATURE}_"
    source = [CATEGORICAL_FEATURE if name.startswith(prefix) else name for name in encoded.index]
    names = next((names for names in (FEATURE_COLUMNS, (*FEATURE_COLUMNS, *PHYSICAL_FEATURES)) if set(source) == set(names)), None)
    if names is None:
        raise ValueError("The fitted feature layout does not map to the six inputs and the physical features.")
    grouped = encoded.groupby(source).sum()
    return LocalExplanation(
        method, family, base, margin,
        {name: float(grouped[name]) for name in names},
        {name: float(value) for name, value in encoded.items()},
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
