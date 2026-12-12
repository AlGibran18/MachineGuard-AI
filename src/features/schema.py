"""Canonical AI4I feature names and target."""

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
