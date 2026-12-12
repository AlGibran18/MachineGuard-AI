from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import (
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_preprocessor,
    split_dataset,
)


@pytest.fixture
def observations():
    rows = np.arange(200)
    labels = (rows % 10 == 0).astype(int)
    return pd.DataFrame(
        {
            "UDI": rows + 1,
            "Product ID": [f"ID-{row}" for row in rows],
            "Type": np.resize(["L", "M", "H"], len(rows)),
            "Air temperature [K]": 298 + rows * 0.01,
            "Process temperature [K]": 308 + rows * 0.01,
            "Rotational speed [rpm]": 1300 + rows,
            "Torque [Nm]": 30 + rows * 0.1,
            "Tool wear [min]": rows,
            "Machine failure": labels,
            **{mode: labels for mode in ("TWF", "HDF", "PWF", "OSF", "RNF")},
        },
        index=pd.Index(rows + 1000, name="observation"),
    )


def test_split_is_stratified_disjoint_and_repeatable(observations):
    splits = split_dataset(observations)
    repeated = split_dataset(observations)
    partitions = (splits.train, splits.validation, splits.test)
    repeated_partitions = (repeated.train, repeated.validation, repeated.test)

    assert [len(part.y) for part in partitions] == [140, 30, 30]
    assert [int(part.y.sum()) for part in partitions] == [14, 3, 3]
    for part, repeated_part in zip(partitions, repeated_partitions):
        assert tuple(part.X.columns) == FEATURE_COLUMNS
        pd.testing.assert_series_equal(part.y, observations.loc[part.X.index, "Machine failure"])
        pd.testing.assert_frame_equal(part.X, repeated_part.X)

    indices = [set(part.X.index) for part in partitions]
    assert set.union(*indices) == set(observations.index)
    assert all(left.isdisjoint(right) for left, right in combinations(indices, 2))


def test_preprocessor_uses_training_statistics_and_keeps_column_order(observations):
    splits = split_dataset(observations)
    preprocessor = build_preprocessor()
    with pytest.raises(NotFittedError):
        check_is_fitted(preprocessor)

    train_values = preprocessor.fit_transform(splits.train.X)
    validation_values = preprocessor.transform(splits.validation.X)
    test_values = preprocessor.transform(splits.test.X)

    expected_names = ["Type_H", "Type_L", "Type_M", *NUMERIC_FEATURES]
    assert preprocessor.get_feature_names_out().tolist() == expected_names
    assert [values.shape for values in (train_values, validation_values, test_values)] == [
        (140, 8),
        (30, 8),
        (30, 8),
    ]

    train_numeric = splits.train.X.loc[:, list(NUMERIC_FEATURES)]
    train_mean = train_numeric.mean()
    train_scale = train_numeric.std(ddof=0)
    np.testing.assert_allclose(train_values[:, 3:].mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(train_values[:, 3:].std(axis=0), 1)
    for part, values in ((splits.validation, validation_values), (splits.test, test_values)):
        expected = (part.X.loc[:, list(NUMERIC_FEATURES)] - train_mean) / train_scale
        np.testing.assert_allclose(values[:, 3:], expected)


def test_preprocessor_handles_unknown_type_and_ignores_extra_columns(observations):
    splits = split_dataset(observations)
    train_rows = observations.loc[splits.train.X.index]
    preprocessor = build_preprocessor().fit(train_rows)

    row = observations.loc[splits.validation.X.index[:1]].assign(Type="unseen")
    encoded = preprocessor.transform(row)

    assert encoded.shape == (1, 8)
    np.testing.assert_array_equal(encoded[0, :3], [0, 0, 0])


def test_split_requires_predictor_columns(observations):
    with pytest.raises(ValueError, match="Missing required AI4I columns: Type"):
        split_dataset(observations.drop(columns="Type"))


def test_split_requires_binary_target(observations):
    with pytest.raises(ValueError, match="Machine failure must contain both binary classes"):
        split_dataset(observations.assign(**{"Machine failure": 2}))
