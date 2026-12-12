import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.analyze_thresholds import select_thresholds
from src.train_baseline import evaluate_predictions


def test_threshold_selection_maximizes_f1_and_precision_at_recall_targets():
    observed = pd.Series([1, 0, 1, 0, 0, 1, 0, 0, 0, 1])
    probabilities = np.array([0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50])

    selected = select_thresholds(*precision_recall_curve(observed, probabilities))

    assert selected == {
        "Reference": 0.50,
        "Max F1": 0.70,
        "Recall >= 50%": 0.85,
        "Recall >= 70%": 0.70,
    }
    metrics = evaluate_predictions(observed, probabilities, threshold=selected["Recall >= 70%"])
    assert metrics["recall"] == 0.75
    assert metrics["true_positives"] == 3
    assert metrics["false_positives"] == 3


def test_tied_recall_options_keep_the_point_with_higher_recall():
    observed = pd.Series([1, 0, 1, 0, 0, 1, 0, 1, 0, 0])
    probabilities = np.array([0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50])

    selected = select_thresholds(*precision_recall_curve(observed, probabilities))

    assert selected["Recall >= 70%"] == 0.60
