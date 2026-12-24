from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src import evaluate_final
from src.features.preprocessing import DataPartition, DataSplits


def test_final_scoring_fits_training_and_predicts_only_test(monkeypatch):
    splits = DataSplits(
        train=DataPartition(pd.DataFrame({"reading": [10, 11]}), pd.Series([1, 0])),
        validation=DataPartition(pd.DataFrame({"reading": [20, 21]}), pd.Series([0, 1])),
        test=DataPartition(pd.DataFrame({"reading": [30, 31]}), pd.Series([0, 1])),
    )
    scores = evaluate_final.FINAL_THRESHOLD + np.array([-0.02, 0.02])
    model = Mock()
    model.fit.return_value = model
    model.predict_proba.return_value = np.column_stack([1 - scores, scores])
    monkeypatch.setattr(evaluate_final, "build_xgboost", lambda: model)

    metrics = evaluate_final.score_final(splits)

    model.fit.assert_called_once_with(splits.train.X, splits.train.y)
    model.predict_proba.assert_called_once_with(splits.test.X)
    assert metrics["true_negatives"] == metrics["true_positives"] == 1
    assert metrics["false_positives"] == metrics["false_negatives"] == 0


def test_final_command_rejects_a_different_dataset_before_splitting(monkeypatch, capsys):
    split = Mock(side_effect=AssertionError("Invalid dataset reached the splitter"))
    monkeypatch.setattr(evaluate_final, "split_dataset", split)
    monkeypatch.setattr(evaluate_final, "load_dataset", lambda path: (pd.DataFrame(), "0" * 64))
    monkeypatch.setattr("sys.argv", ["evaluate_final", "--data", "other.csv"])

    with pytest.raises(SystemExit) as error:
        evaluate_final.main()

    assert error.value.code == 2
    assert "SHA-256 differs from the original benchmark" in capsys.readouterr().err
    split.assert_not_called()
