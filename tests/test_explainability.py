import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.models.boosting import build_raw_xgboost, build_xgboost
from src.models.explainability import explain_margins, select_example_positions


PHYSICAL = ["Mechanical power [W]", "Temperature difference [K]", "Torque-wear load [min Nm]"]


@pytest.mark.parametrize("build,calculated", [(build_xgboost, PHYSICAL), (build_raw_xgboost, [])])
def test_tree_shap_follows_fitted_feature_order_and_reconstructs_predictions(build, calculated):
    rows = np.arange(72)
    features = pd.DataFrame({
        "Type": np.resize(["L", "M", "H"], len(rows)),
        "Air temperature [K]": 298 + rows * 0.01,
        "Process temperature [K]": 308 + rows * 0.02,
        "Rotational speed [rpm]": 1300 + rows * 3,
        "Torque [Nm]": 20 + rows * 0.4,
        "Tool wear [min]": rows,
    })
    labels = pd.Series((rows % 7 < 2).astype(int))
    pipeline = build().fit(features.iloc[:54], labels.iloc[:54])
    validation = features.iloc[54:]

    result = explain_margins(pipeline, validation)

    assert result.contributions.columns.tolist() == [
        "Type_H", "Type_L", "Type_M", "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", *calculated,
    ]
    pd.testing.assert_index_equal(result.contributions.index, validation.index)
    reconstructed = result.base_values + result.contributions.to_numpy().sum(axis=1, dtype=np.float64)
    expected_margins = pipeline[-1].predict(pipeline[:-1].transform(validation), output_margin=True)
    np.testing.assert_allclose(reconstructed, expected_margins, rtol=1e-6, atol=2e-5)
    np.testing.assert_allclose(expit(result.margins), pipeline.predict_proba(validation)[:, 1], atol=1e-8)


def test_examples_use_frozen_threshold_and_break_ties_by_source_index():
    labels = pd.Series([1, 1, 0, 0, 1, 1, 0], index=[19, 10, 8, 3, 2, 1, 5])
    probabilities = np.array([0.50, 0.50, 0.6, 0.7, 0.45, 0.40, 0.1])

    assert select_example_positions(labels, probabilities, 0.5) == {
        "detected_failure": 1,
        "alert_without_recorded_failure": 2,
        "missed_failure": 4,
    }
