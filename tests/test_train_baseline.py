import numpy as np
import pandas as pd
import pytest

from src.train_baseline import evaluate_predictions


def test_ranking_uses_probabilities_when_every_score_is_below_threshold():
    metrics = evaluate_predictions(pd.Series([0, 1]), np.array([0.1, 0.4]))

    assert metrics["average_precision"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0.0
    assert metrics["false_negatives"] == 1
    assert metrics["true_positives"] == 0


def test_classification_counts_treat_the_threshold_as_inclusive():
    metrics = evaluate_predictions(
        pd.Series([0, 0, 1, 1, 1]), np.array([0.1, 0.7, 0.2, 0.5, 0.9])
    )

    assert metrics["true_negatives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_positives"] == 2
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
