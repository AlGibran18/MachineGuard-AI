"""Compatibility imports for feature preparation."""

from src.features.preprocessing import (
    DEFAULT_RANDOM_STATE,
    DataPartition,
    DataSplits,
    build_preprocessor,
    split_dataset,
)
from src.features.schema import CATEGORICAL_FEATURE, FEATURE_COLUMNS, NUMERIC_FEATURES, TARGET_COLUMN

__all__ = [
    "CATEGORICAL_FEATURE",
    "DEFAULT_RANDOM_STATE",
    "DataPartition",
    "DataSplits",
    "FEATURE_COLUMNS",
    "NUMERIC_FEATURES",
    "TARGET_COLUMN",
    "build_preprocessor",
    "split_dataset",
]
