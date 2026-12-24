"""Build the fixed CPU XGBoost pipelines for the AI4I benchmark."""

from sklearn.pipeline import Pipeline, make_pipeline
from xgboost import XGBClassifier

from src.features.physics import build_physical_preprocessor
from src.features.preprocessing import DEFAULT_RANDOM_STATE, build_preprocessor


def build_classifier() -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        min_child_weight=1,
        subsample=1.0,
        colsample_bytree=1.0,
        scale_pos_weight=1.0,
        tree_method="hist",
        device="cpu",
        n_jobs=1,
        random_state=DEFAULT_RANDOM_STATE,
    )


def build_xgboost() -> Pipeline:
    """Return the current benchmark model, which adds physical features to the six inputs."""
    return make_pipeline(build_physical_preprocessor(), build_classifier())


def build_raw_xgboost() -> Pipeline:
    """Return the version 1.0 model on the six raw inputs, kept to reproduce its reports."""
    return make_pipeline(build_preprocessor(), build_classifier())
