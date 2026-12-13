import numpy as np
import pandas as pd

from src.anomaly.isolation_forest import fit_isolation_forest
from src.evaluate_anomalies import alert_overlap
from src.features.preprocessing import DataPartition


def test_fit_and_threshold_use_only_training_rows_without_recorded_failures():
    rows = np.arange(120)
    features = pd.DataFrame({
        "Type": np.resize(["L", "M", "H"], len(rows)),
        "Air temperature [K]": 298 + rows * 0.01,
        "Process temperature [K]": 308 + rows * 0.02,
        "Rotational speed [rpm]": 1300 + rows * 3,
        "Torque [Nm]": 20 + rows * 0.4,
        "Tool wear [min]": rows,
    })
    labels = pd.Series((rows % 6 == 0).astype(int), index=features.index)
    reference = features.loc[labels.eq(0)]
    altered = features.copy()
    altered.loc[labels.eq(1), "Torque [Nm]"] = 900

    first = fit_isolation_forest(DataPartition(features, labels))
    second = fit_isolation_forest(DataPartition(altered, labels))
    scores = first.score(reference)

    np.testing.assert_array_equal(second.score(reference), scores)
    assert first.threshold == second.threshold == np.quantile(scores, 0.99, method="higher")
    np.testing.assert_array_equal(first.flag(reference), scores >= first.threshold)
    assert first.flag(reference.loc[[reference.index[np.argmax(scores)]]])[0]


def test_alert_overlap_counts_all_four_outcomes():
    isolation_alerts = np.array([True, True, False, True, False])
    xgboost_alerts = np.array([True, False, True, False, False])

    assert alert_overlap(isolation_alerts, xgboost_alerts) == {
        "observations": 5,
        "both": 1,
        "isolation_forest_only": 2,
        "xgboost_only": 1,
        "neither": 1,
    }
