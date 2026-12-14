"""Measure batch feature and score drift for a verified AI4I XGBoost run."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.ai4i import DEFAULT_DATA_PATH
from src.models.artifacts import MANIFEST_TAG, load_run_splits, require_verified_run
from src.monitoring.drift import (
    ORIGINAL,
    SHIFTED,
    TORQUE_COLUMN,
    TORQUE_SHIFT_NM,
    TRAINING,
    feature_distances,
    shift_torque,
    summarize_scores,
)
from src.track_experiment import tracking_uri


def write_plot(
    path: Path, inputs: dict[str, pd.DataFrame], scores: dict[str, np.ndarray], threshold: float
) -> None:
    figure = Figure(figsize=(11, 4.5), layout="constrained")
    torque_axis, score_axis = figure.subplots(1, 2, sharey=True)
    windows = {
        TRAINING: ("Training reference", "#57646b", "-"),
        ORIGINAL: ("Original validation", "#17657c", "--"),
        SHIFTED: ("Shifted validation", "#b34e21", "-."),
    }
    for name, (label, color, linestyle) in windows.items():
        torque_axis.ecdf(inputs[name][TORQUE_COLUMN], label=label, color=color, linestyle=linestyle)
        score_axis.ecdf(scores[name], label=label, color=color, linestyle=linestyle)
    torque_axis.set_title("Torque")
    torque_axis.set_xlabel("Torque (Nm)")
    torque_axis.set_ylabel("Cumulative share of observations")
    torque_axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    score_axis.set_title("XGBoost failure score")
    score_axis.set_xlabel("Failure score")
    score_axis.set_xlim(0, 1)
    score_axis.xaxis.set_major_formatter(PercentFormatter(1.0))
    score_axis.axvline(threshold, label="Model alert threshold", color="#30373b", linestyle=":")
    for axis in (torque_axis, score_axis):
        axis.grid(alpha=0.22)
        axis.legend(loc="lower right")
    figure.savefig(path, dpi=125)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Finished and verified XGBoost MLflow run")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the original AI4I CSV")
    parser.add_argument("--store", type=Path, default=Path("mlruns"), help="Local MLflow store directory")
    parser.add_argument("--output", type=Path, help="Directory for the JSON summary and plot")
    args = parser.parse_args()

    try:
        client = MlflowClient(tracking_uri=tracking_uri(args.store))
        run = client.get_run(args.run_id)
        require_verified_run(run)
        model, splits = load_run_splits(client, run, args.data)
        inputs = {
            TRAINING: splits.train.X,
            ORIGINAL: splits.validation.X,
            SHIFTED: shift_torque(splits.validation.X),
        }
        scores = {
            TRAINING: model.pipeline.predict_proba(inputs[TRAINING])[:, 1],
            ORIGINAL: model.failure_probabilities,
            SHIFTED: model.pipeline.predict_proba(inputs[SHIFTED])[:, 1],
        }
        report = {
            "run_id": run.info.run_id,
            "model_manifest_sha256": run.data.tags[MANIFEST_TAG],
            "dataset_sha256": run.data.params["dataset_sha256"],
            "git_commit": run.data.tags["mlflow.source.git.commit"],
            "split_seed": int(run.data.params["split_seed"]),
            "row_counts": {name: len(window) for name, window in inputs.items()},
            "simulation": {"feature": TORQUE_COLUMN, "offset_nm": TORQUE_SHIFT_NM},
            "features": feature_distances(inputs),
            "scores": summarize_scores(scores, model.threshold),
        }
        output = args.output or (args.store / "drift" / run.info.run_id)
        contents = json.dumps(report, indent=2, allow_nan=False)
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output) as pending:
            directory = Path(pending)
            write_plot(directory / "drift_distributions.png", inputs, scores, model.threshold)
            (directory / "summary.json").write_text(contents + "\n", encoding="utf-8")
            for filename in ("drift_distributions.png", "summary.json"):
                (directory / filename).replace(output / filename)
    except (OSError, ValueError, KeyError, MlflowException) as error:
        parser.error(str(error))

    print(contents)


if __name__ == "__main__":
    main()
