import sys
from hashlib import sha256

import pandas as pd
import pytest

from src import analyze_thresholds, train_baseline
from src.dataset import load_dataset
from src.preprocessing import FEATURE_COLUMNS


@pytest.fixture
def observations():
    return pd.DataFrame(
        {
            "UDI": [1, 2],
            "Product ID": ["M14860", "L47181"],
            "Type": ["M", "L"],
            "Air temperature [K]": [298.1, 298.2],
            "Process temperature [K]": [308.6, 308.7],
            "Rotational speed [rpm]": [1551, 1408],
            "Torque [Nm]": [42.8, 46.3],
            "Tool wear [min]": [0, 3],
            "Machine failure": [0, 1],
            "TWF": [0, 0],
            "HDF": [0, 0],
            "PWF": [0, 0],
            "OSF": [0, 0],
            "RNF": [0, 0],
        }
    )


def test_load_dataset_records_the_hash_of_the_file_read(tmp_path, observations):
    path = tmp_path / "observations.csv"
    observations.to_csv(path, index=False)

    data, digest = load_dataset(path)

    pd.testing.assert_frame_equal(data, observations)
    assert digest == sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        ("Type", ["M", None], "Missing values in AI4I columns: Type"),
        ("Type", ["M", "X"], "Type must be one of L, M, or H"),
        ("Tool wear [min]", [0, 2.5], "Expected integer values"),
        ("Torque [Nm]", ["bad", "42.8"], "Expected numeric values"),
        ("Torque [Nm]", [42.8, float("inf")], "operating readings must be finite"),
        ("Rotational speed [rpm]", [1551, 0], "speed must be positive"),
        ("Machine failure", [0, 2], "labels must contain only 0 or 1"),
        ("UDI", [1, 1], "UDI must contain unique positive integers"),
    ],
)
def test_load_dataset_rejects_invalid_values(tmp_path, observations, column, values, message):
    path = tmp_path / "invalid.csv"
    observations[column] = values
    observations.to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        load_dataset(path)


def test_load_dataset_rejects_missing_columns(tmp_path, observations):
    path = tmp_path / "missing.csv"
    observations.drop(columns="Type").to_csv(path, index=False)

    with pytest.raises(ValueError, match="Missing columns.*Type"):
        load_dataset(path)


@pytest.mark.parametrize("entrypoint", [train_baseline.main, analyze_thresholds.main])
def test_entrypoints_reject_duplicate_predictors_with_distinct_ids(
    tmp_path, monkeypatch, capsys, observations, entrypoint
):
    path = tmp_path / "duplicate.csv"
    for column in FEATURE_COLUMNS:
        observations.loc[1, column] = observations.loc[0, column]
    observations.to_csv(path, index=False)
    monkeypatch.setattr(sys, "argv", ["script", "--data", str(path)])

    with pytest.raises(SystemExit) as error:
        entrypoint()

    assert error.value.code == 2
    assert "duplicate AI4I observations with identical predictor values" in capsys.readouterr().err
