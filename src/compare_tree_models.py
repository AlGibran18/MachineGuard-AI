"""Compare two tree classifiers with the unweighted AI4I Logistic Regression reference."""

import argparse
import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data.validation import DEFAULT_DATA_PATH, load_dataset
from src.features.preprocessing import DEFAULT_RANDOM_STATE, build_preprocessor, split_dataset
from src.models.evaluation import CV_FOLDS, FALSE_POSITIVE_BUDGET, compare_models
from src.models.logistic import build_logistic_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the AI4I CSV")
    args = parser.parse_args()

    models = {
        "logistic_regression": build_logistic_baseline(),
        "decision_tree": make_pipeline(
            build_preprocessor(),
            DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=DEFAULT_RANDOM_STATE),
        ),
        "random_forest": make_pipeline(
            build_preprocessor(),
            RandomForestClassifier(
                n_estimators=100, max_depth=8, min_samples_leaf=5, random_state=DEFAULT_RANDOM_STATE
            ),
        ),
    }
    try:
        data, dataset_sha256 = load_dataset(args.data)
        splits = split_dataset(data)
        train, validation = splits.train, splits.validation
        results = compare_models(models, train, validation)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    report = {
        "dataset_sha256": dataset_sha256,
        "split_seed": DEFAULT_RANDOM_STATE,
        "training_observations": len(train.y),
        "training_failures": int(train.y.sum()),
        "cross_validation_folds": CV_FOLDS,
        "validation_observations": len(validation.y),
        "validation_failures": int(validation.y.sum()),
        "false_positive_budget": FALSE_POSITIVE_BUDGET,
        "models": results,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
