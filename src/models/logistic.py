"""Build the fixed Logistic Regression reference pipeline."""

from typing import Literal

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from src.features.preprocessing import build_preprocessor


def build_logistic_baseline(*, class_weight: Literal["balanced"] | None = None) -> Pipeline:
    """Return the unfitted Logistic Regression baseline with its preprocessing."""
    return make_pipeline(
        build_preprocessor(),
        LogisticRegression(solver="lbfgs", class_weight=class_weight, max_iter=1000),
    )
