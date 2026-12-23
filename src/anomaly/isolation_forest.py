"""Fit and score the Isolation Forest benchmark."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline, make_pipeline

from src.features.preprocessing import DEFAULT_RANDOM_STATE, DataPartition, build_preprocessor


N_ESTIMATORS = 200
REFERENCE_QUANTILE = 0.99
QUANTILE_METHOD = "higher"
# Threshold and validation flags recorded in reports/ISOLATION_FOREST_VALIDATION.md.
BENCHMARK_THRESHOLD = 0.6250994933966336
BENCHMARK_VALIDATION_FLAGS = 22


@dataclass(frozen=True)
class AnomalyDetector:
    pipeline: Pipeline
    threshold: float

    def score(self, inputs: pd.DataFrame) -> np.ndarray:
        """Return scores that increase as operating conditions become more unusual."""
        return -self.pipeline.score_samples(inputs)

    def flag(self, inputs: pd.DataFrame) -> np.ndarray:
        """Raise an alert at or above the training reference threshold."""
        return self.score(inputs) >= self.threshold


def fit_isolation_forest(train: DataPartition) -> AnomalyDetector:
    """Fit preprocessing, trees, and the alert threshold on no-failure training rows."""
    reference = train.X.loc[train.y.eq(0)]
    if reference.empty:
        raise ValueError("Isolation Forest requires training rows with no recorded failure.")

    pipeline = make_pipeline(
        build_preprocessor(),
        IsolationForest(n_estimators=N_ESTIMATORS, random_state=DEFAULT_RANDOM_STATE),
    ).fit(reference)
    reference_scores = -pipeline.score_samples(reference)
    threshold = float(np.quantile(reference_scores, REFERENCE_QUANTILE, method=QUANTILE_METHOD))
    return AnomalyDetector(pipeline, threshold)
