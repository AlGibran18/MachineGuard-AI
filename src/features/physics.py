"""Derive physical quantities from the six AI4I inputs."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features.schema import CATEGORICAL_FEATURE, NUMERIC_FEATURES


AIR, PROCESS, SPEED, TORQUE, WEAR = NUMERIC_FEATURES
POWER, TEMPERATURE_DIFFERENCE, STRAIN = "Mechanical power [W]", "Temperature difference [K]", "Torque-wear load [min Nm]"
PHYSICAL_FEATURES = (POWER, TEMPERATURE_DIFFERENCE, STRAIN)


def add_physical_features(inputs: pd.DataFrame) -> pd.DataFrame:
    """Append quantities computed from each row alone, so nothing is learned from other rows."""
    return inputs.assign(**{
        POWER: inputs[TORQUE] * inputs[SPEED] * 2 * np.pi / 60,
        TEMPERATURE_DIFFERENCE: inputs[PROCESS] - inputs[AIR],
        STRAIN: inputs[TORQUE] * inputs[WEAR],
    })


def physical_feature_names(_transformer: FunctionTransformer, names: np.ndarray) -> np.ndarray:
    return np.array([*names, *PHYSICAL_FEATURES], dtype=object)


def build_physical_preprocessor(features: tuple[str, ...] = PHYSICAL_FEATURES) -> Pipeline:
    """Return an unfitted preprocessor with the raw inputs and the chosen physical features."""
    return make_pipeline(
        FunctionTransformer(add_physical_features, feature_names_out=physical_feature_names),
        ColumnTransformer(
            [
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [CATEGORICAL_FEATURE]),
                ("numeric", StandardScaler(), [*NUMERIC_FEATURES, *features]),
            ],
            verbose_feature_names_out=False,
        ),
    )


def documented_failure_rules(inputs: pd.DataFrame) -> pd.Series:
    """Apply the three deterministic failure rules that UCI publishes for the synthetic data."""
    values = add_physical_features(inputs)
    heat = values[TEMPERATURE_DIFFERENCE].lt(8.6) & values[SPEED].lt(1380)
    power = values[POWER].lt(3500) | values[POWER].gt(9000)
    overstrain = values[STRAIN].gt(values[CATEGORICAL_FEATURE].map({"L": 11000, "M": 12000, "H": 13000}))
    return heat | power | overstrain
