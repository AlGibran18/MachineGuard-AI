"""Build the fixed Random Forest pipeline from the tree-model comparison."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline, make_pipeline

from src.features.preprocessing import DEFAULT_RANDOM_STATE, build_preprocessor


def build_random_forest() -> Pipeline:
    return make_pipeline(
        build_preprocessor(),
        RandomForestClassifier(
            n_estimators=100, max_depth=8, min_samples_leaf=5, random_state=DEFAULT_RANDOM_STATE
        ),
    )
