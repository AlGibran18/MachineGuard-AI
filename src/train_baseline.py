"""Train the first AI4I classifiers and report validation metrics as JSON."""

import argparse
import json
from pathlib import Path

from sklearn.dummy import DummyClassifier

from src.data.validation import DEFAULT_DATA_PATH, load_dataset
from src.features.preprocessing import DEFAULT_RANDOM_STATE, split_dataset
from src.models.evaluation import DECISION_THRESHOLD, evaluate_predictions
from src.models.logistic import build_logistic_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the AI4I CSV")
    args = parser.parse_args()

    try:
        data, dataset_sha256 = load_dataset(args.data)
        splits = split_dataset(data, random_state=DEFAULT_RANDOM_STATE)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    train, validation = splits.train, splits.validation
    models = {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "logistic_regression": build_logistic_baseline(),
    }

    results = {}
    for name, model in models.items():
        model.fit(train.X, train.y)
        failure_probabilities = model.predict_proba(validation.X)[:, 1]
        results[name] = evaluate_predictions(validation.y, failure_probabilities)

    report = {
        "dataset_sha256": dataset_sha256,
        "split_seed": DEFAULT_RANDOM_STATE,
        "decision_threshold": DECISION_THRESHOLD,
        "training_observations": len(train.y),
        "training_failures": int(train.y.sum()),
        "validation_observations": len(validation.y),
        "validation_failures": int(validation.y.sum()),
        "models": results,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
