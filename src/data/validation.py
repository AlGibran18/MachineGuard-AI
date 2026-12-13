"""Read and validate AI4I CSV data before a benchmark run."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype, is_string_dtype

from src.data.ai4i import DEFAULT_DATA_PATH as DEFAULT_DATA_PATH
from src.features.schema import CATEGORICAL_FEATURE, FEATURE_COLUMNS, NUMERIC_FEATURES, TARGET_COLUMN


LABEL_COLUMNS = (TARGET_COLUMN, "TWF", "HDF", "PWF", "OSF", "RNF")
EXPECTED_COLUMNS = ("UDI", "Product ID", *FEATURE_COLUMNS, *LABEL_COLUMNS)
INTEGER_COLUMNS = ("UDI", "Rotational speed [rpm]", "Tool wear [min]", *LABEL_COLUMNS)
POSITIVE_READINGS = ("Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]")


def load_dataset(path: Path) -> tuple[pd.DataFrame, str]:
    """Return the validated observations and the SHA-256 of the bytes read."""
    content = path.read_bytes()
    data = pd.read_csv(BytesIO(content))
    missing = sorted(set(EXPECTED_COLUMNS) - set(data.columns))
    unexpected = sorted(set(data.columns) - set(EXPECTED_COLUMNS))
    if missing or unexpected:
        raise ValueError(f"Invalid AI4I CSV schema. Missing columns: {missing}. Unexpected columns: {unexpected}.")
    if data.empty:
        raise ValueError("The AI4I CSV contains no observations.")
    missing_values = data.columns[data.isna().any()].tolist()
    if missing_values:
        raise ValueError(f"Missing values in AI4I columns: {', '.join(missing_values)}.")

    invalid_integers = [column for column in INTEGER_COLUMNS if not is_integer_dtype(data[column])]
    if invalid_integers:
        raise ValueError(f"Expected integer values in AI4I columns: {', '.join(invalid_integers)}.")
    invalid_numbers = [
        column for column in NUMERIC_FEATURES
        if not is_numeric_dtype(data[column]) or is_bool_dtype(data[column])
    ]
    if invalid_numbers:
        raise ValueError(f"Expected numeric values in AI4I columns: {', '.join(invalid_numbers)}.")

    readings = data.loc[:, list(NUMERIC_FEATURES)]
    if not np.isfinite(readings.to_numpy(dtype=float)).all():
        raise ValueError("AI4I operating readings must be finite.")
    if readings.lt(0).any().any() or readings.loc[:, list(POSITIVE_READINGS)].le(0).any().any():
        raise ValueError("Temperatures and speed must be positive. Torque and tool wear must be nonnegative.")
    if not data[CATEGORICAL_FEATURE].isin(["L", "M", "H"]).all():
        raise ValueError("AI4I Type must be one of L, M, or H.")
    if not data.loc[:, list(LABEL_COLUMNS)].isin([0, 1]).all().all():
        raise ValueError("Machine failure and failure-mode labels must contain only 0 or 1.")

    if data["UDI"].le(0).any() or not data["UDI"].is_unique:
        raise ValueError("AI4I UDI must contain unique positive integers.")
    product_ids = data["Product ID"]
    if not is_string_dtype(product_ids) or product_ids.str.strip().eq("").any():
        raise ValueError("AI4I Product ID must contain nonempty text.")
    duplicates = int(data.duplicated(subset=list(FEATURE_COLUMNS)).sum())
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate AI4I observations with identical predictor values.")

    return data, sha256(content).hexdigest()
