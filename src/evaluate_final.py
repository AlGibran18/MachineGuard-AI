"""Score the validation-selected XGBoost pipeline on the AI4I test split."""

import argparse
import json
from pathlib import Path

from src.data.ai4i import BENCHMARK_SHA256, DEFAULT_DATA_PATH
from src.data.validation import load_dataset
from src.features.preprocessing import DEFAULT_RANDOM_STATE, DataSplits, split_dataset
from src.models.boosting import build_xgboost
from src.models.evaluation import evaluate_predictions


FINAL_THRESHOLD = 0.16947101056575775


def score_final(splits: DataSplits) -> dict[str, float | int]:
    """Fit on the original training split and apply the frozen threshold to test."""
    model = build_xgboost().fit(splits.train.X, splits.train.y)
    test_probabilities = model.predict_proba(splits.test.X)[:, 1]
    return evaluate_predictions(splits.test.y, test_probabilities, threshold=FINAL_THRESHOLD)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the original AI4I CSV")
    args = parser.parse_args()

    try:
        data, dataset_sha256 = load_dataset(args.data)
        if dataset_sha256 != BENCHMARK_SHA256:
            raise ValueError("The CSV SHA-256 differs from the original benchmark. Use the UCI source file.")
        splits = split_dataset(data)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    report = {
        "model": "xgboost",
        "dataset_sha256": dataset_sha256,
        "split_seed": DEFAULT_RANDOM_STATE,
        "decision_threshold": FINAL_THRESHOLD,
        "threshold_source": "validation",
        "training_observations": len(splits.train.y),
        "training_failures": int(splits.train.y.sum()),
        "test_observations": len(splits.test.y),
        "test_failures": int(splits.test.y.sum()),
        "test_metrics": score_final(splits),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
