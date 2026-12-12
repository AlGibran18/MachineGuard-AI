import numpy as np
import pandas as pd

from src.compare_class_weights import threshold_within_false_positive_budget
from src.train_baseline import evaluate_predictions


def test_threshold_detects_most_failures_then_uses_fewer_false_positives():
    observed = pd.Series([1, 0, 1, 1, 0])
    probabilities = np.array([0.90, 0.80, 0.70, 0.60, 0.50])

    threshold = threshold_within_false_positive_budget(observed, probabilities, budget=2)
    result = evaluate_predictions(observed, probabilities, threshold=threshold)

    assert threshold == 0.60
    assert result["true_positives"] == 3
    assert result["false_positives"] == 1


def test_tied_scores_cannot_split_alerts_to_meet_the_budget():
    observed = pd.Series([1, 0, 1])
    probabilities = np.array([0.90, 0.90, 0.40])

    threshold = threshold_within_false_positive_budget(observed, probabilities, budget=0)
    result = evaluate_predictions(observed, probabilities, threshold=threshold)

    assert np.isfinite(threshold) and threshold > probabilities.max()
    assert result["true_positives"] == result["false_positives"] == 0
