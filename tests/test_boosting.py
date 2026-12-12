import numpy as np
import pandas as pd

from src.features.preprocessing import DataPartition
from src.models.boosting import build_xgboost
from src.models.evaluation import CV_FOLDS, FALSE_POSITIVE_BUDGET, compare_models


def test_xgboost_pipeline_runs_through_shared_cross_validation_and_budget():
    rows = np.arange(60)
    features = pd.DataFrame(
        {
            "Type": np.resize(["L", "M", "H"], len(rows)),
            "Air temperature [K]": 298 + rows * 0.01,
            "Process temperature [K]": 308 + rows * 0.02,
            "Rotational speed [rpm]": 1300 + rows * 3,
            "Torque [Nm]": 20 + rows * 0.4,
            "Tool wear [min]": rows,
        }
    )
    labels = pd.Series((rows % 4 == 0).astype(int))
    train = DataPartition(features.iloc[:40], labels.iloc[:40])
    validation = DataPartition(features.iloc[40:], labels.iloc[40:])

    result = compare_models({"xgboost": build_xgboost()}, train, validation)["xgboost"]

    fold_scores = result["training_cv_average_precision"]["fold_scores"]
    assert len(fold_scores) == CV_FOLDS
    assert all(0.0 <= score <= 1.0 for score in fold_scores)
    budget = result["validation"]["within_false_positive_budget"]
    assert budget["false_positives"] <= FALSE_POSITIVE_BUDGET
    assert budget["true_positives"] + budget["false_negatives"] == validation.y.sum()
