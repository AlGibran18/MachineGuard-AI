"""Compare fixed XGBoost and Random Forest pipelines on the same AI4I splits."""

import argparse
import json
from pathlib import Path

from src.data.validation import DEFAULT_DATA_PATH, load_dataset
from src.features.preprocessing import DEFAULT_RANDOM_STATE, split_dataset
from src.models.boosting import build_raw_xgboost
from src.models.evaluation import CV_FOLDS, FALSE_POSITIVE_BUDGET, compare_models
from src.models.forest import build_random_forest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the AI4I CSV")
    args = parser.parse_args()

    models = {"random_forest": build_random_forest(), "xgboost": build_raw_xgboost()}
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
