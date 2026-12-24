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


def explain_linear(pipeline: Pipeline, inputs: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Split Logistic Regression log-odds into coefficient times transformed value."""
    preprocessor, classifier = pipeline[:-1], pipeline[-1]
    transformed = np.asarray(preprocessor.transform(inputs), dtype=np.float64)
    contributions = pd.DataFrame(transformed * classifier.coef_[0], columns=preprocessor.get_feature_names_out())
    return contributions, np.full(len(inputs), classifier.intercept_[0]), pipeline.decision_function(inputs)


def explain_observations(pipeline: Pipeline, inputs: pd.DataFrame, probabilities: np.ndarray) -> list[LocalExplanation]:
    """Explain served scores in one pass and check that every explanation reproduces its score."""
    classifier = pipeline[-1]
    if isinstance(classifier, XGBClassifier):
        method, family = "exact_tree_shap", "xgboost"
        result = explain_margins(pipeline, inputs)
        encoded, bases, margins = result.contributions.astype(np.float64), result.base_values, result.margins
    elif isinstance(classifier, LogisticRegression):
        method, family = "linear_log_odds", "logistic-regression"
        encoded, bases, margins = explain_linear(pipeline, inputs)
    else:
        raise ValueError("Explanations support XGBoost and Logistic Regression classifiers.")

    # One-hot columns are named Type_<level>. Their sum is the contribution of the machine type.
    prefix = f"{CATEGORICAL_FEATURE}_"
    source = [CATEGORICAL_FEATURE if name.startswith(prefix) else name for name in encoded.columns]
    names = next((names for names in (FEATURE_COLUMNS, (*FEATURE_COLUMNS, *PHYSICAL_FEATURES)) if set(source) == set(names)), None)
    if names is None:
        raise ValueError("The fitted feature layout does not map to the six inputs and the physical features.")

    explanations = []
    for values, base, margin, probability in zip(encoded.to_numpy(), bases, margins, probabilities, strict=True):
        base, margin = float(base), float(margin)
        if not reconstructs_margin(base, values, margin):
            raise ValueError("The contributions do not reconstruct the model margin.")
        if not matches_score(margin, float(probability)):
            raise ValueError("The explained margin does not match the served failure score.")
        grouped = dict.fromkeys(names, 0.0)
        for name, value in zip(source, values, strict=True):
            grouped[name] += float(value)
        explanations.append(LocalExplanation(
            method, family, base, margin, grouped,
            {name: float(value) for name, value in zip(encoded.columns, values, strict=True)},
        ))
    return explanations


def explain_observation(pipeline: Pipeline, inputs: pd.DataFrame, probability: float) -> LocalExplanation:
    """Explain one served score and check that the explanation reproduces it."""
    if len(inputs) != 1:
        raise ValueError("Provide exactly one observation to explain.")
    return explain_observations(pipeline, inputs, np.array([probability]))[0]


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
