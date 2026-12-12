"""Prepare AI4I data for supervised machine failure classification."""

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CATEGORICAL_FEATURE = "Type"
NUMERIC_FEATURES = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)
FEATURE_COLUMNS = (CATEGORICAL_FEATURE, *NUMERIC_FEATURES)
TARGET_COLUMN = "Machine failure"
DEFAULT_RANDOM_STATE = 42


@dataclass(frozen=True)
class DataPartition:
    X: pd.DataFrame
    y: pd.Series


@dataclass(frozen=True)
class DataSplits:
    train: DataPartition
    validation: DataPartition
    test: DataPartition


def split_dataset(
    data: pd.DataFrame, *, random_state: int = DEFAULT_RANDOM_STATE
) -> DataSplits:
    """Select the approved inputs and split rows into 70/15/15 stratified partitions."""
    required_columns = (*FEATURE_COLUMNS, TARGET_COLUMN)
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"Missing required AI4I columns: {', '.join(missing_columns)}")

    features = data.loc[:, list(FEATURE_COLUMNS)]
    target = data[TARGET_COLUMN]
    if not target.isin([0, 1]).all() or target.nunique() != 2:
        raise ValueError(f"{TARGET_COLUMN} must contain both binary classes (0 and 1).")

    X_train, X_holdout, y_train, y_holdout = train_test_split(
        features, target, test_size=0.30, stratify=target, random_state=random_state
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_holdout, y_holdout, test_size=0.50, stratify=y_holdout, random_state=random_state
    )
    if any(labels.nunique() != 2 for labels in (y_train, y_validation, y_test)):
        raise ValueError("Each partition needs both classes. Provide more labeled rows.")

    return DataSplits(
        train=DataPartition(X_train, y_train),
        validation=DataPartition(X_validation, y_validation),
        test=DataPartition(X_test, y_test),
    )


def build_preprocessor() -> ColumnTransformer:
    """Return an unfitted encoder and scaler for use inside a model pipeline."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [CATEGORICAL_FEATURE],
            ),
            ("numeric", StandardScaler(), list(NUMERIC_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
