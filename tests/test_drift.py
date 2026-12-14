import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.features.schema import FEATURE_COLUMNS
from src.monitoring.drift import (
    ORIGINAL,
    SHIFTED,
    TORQUE_COLUMN,
    TORQUE_SHIFT_NM,
    TRAINING,
    feature_distances,
    shift_torque,
    summarize_scores,
)


def test_paired_torque_shift_changes_only_torque_and_preserves_reference_distances():
    validation = pd.DataFrame(
        [
            ["L", 301.0, 309.0, 1450, 30.0, 5],
            ["M", 302.0, 310.0, 1500, 40.0, 20],
        ],
        columns=FEATURE_COLUMNS,
        index=[17, 9],
    )
    original = validation.copy()
    shifted = shift_torque(validation)
    assert_frame_equal(validation, original)
    assert_frame_equal(shifted, shift_torque(validation))
    pd.testing.assert_series_equal(shifted[TORQUE_COLUMN], original[TORQUE_COLUMN] + TORQUE_SHIFT_NM)

    training = original.assign(Type=["H", "L"])
    features = feature_distances({TRAINING: training, ORIGINAL: validation, SHIFTED: shifted})
    assert tuple(features) == FEATURE_COLUMNS
    assert features["Type"] == {
        "metric": "total_variation",
        "unit": "proportion",
        "training_to_original": 0.5,
        "training_to_shifted": 0.5,
        "original_to_shifted": 0.0,
    }
    assert features[TORQUE_COLUMN] == {
        "metric": "wasserstein_1",
        "unit": "Nm",
        "training_to_original": 0.0,
        "training_to_shifted": TORQUE_SHIFT_NM,
        "original_to_shifted": TORQUE_SHIFT_NM,
    }
    for column in validation.columns.drop(TORQUE_COLUMN):
        pd.testing.assert_series_equal(shifted[column], original[column])
        assert features[column]["original_to_shifted"] == 0.0


def test_score_drift_reports_distances_and_counts_scores_at_the_frozen_threshold():
    scores = {
        TRAINING: np.array([0.0, 0.25]),
        ORIGINAL: np.array([0.25, 0.5]),
        SHIFTED: np.array([0.5, 0.75]),
    }
    summary = summarize_scores(scores, threshold=0.5)

    assert summary["decision_threshold"] == 0.5
    assert summary["training_to_original"] == pytest.approx(0.25)
    assert summary["training_to_shifted"] == pytest.approx(0.5)
    assert summary["original_to_shifted"] == pytest.approx(0.25)
    assert summary["windows"] == {
        TRAINING: {"mean_score": 0.125, "alert_count": 0},
        ORIGINAL: {"mean_score": 0.375, "alert_count": 1},
        SHIFTED: {"mean_score": 0.625, "alert_count": 2},
    }
