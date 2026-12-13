"""Explain verified XGBoost predictions on the original AI4I validation split."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.figure import Figure
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from scipy.special import expit

from src.data.ai4i import DEFAULT_DATA_PATH
from src.features.preprocessing import DataPartition
from src.models.artifacts import MANIFEST_TAG, SCORE_ATOL, SCORE_RTOL, VerifiedModel, load_run_validation
from src.models.explainability import MARGIN_ATOL, MARGIN_RTOL, explain_margins, select_example_positions
from src.track_experiment import tracking_uri


def explain_validation(model: VerifiedModel, validation: DataPartition) -> dict[str, object]:
    explanation = explain_margins(model.pipeline, validation.X)
    probabilities = model.failure_probabilities
    reconstructed_probabilities = expit(explanation.margins)
    if not np.allclose(reconstructed_probabilities, probabilities, rtol=SCORE_RTOL, atol=SCORE_ATOL):
        raise ValueError("The explained margins do not match the verified failure probabilities.")

    positions = select_example_positions(validation.y, probabilities, model.threshold)
    return {
        "validation_rows": len(validation.X),
        "decision_threshold": model.threshold,
        "feature_names": explanation.contributions.columns.tolist(),
        "mean_absolute_shap": explanation.contributions.abs().mean().sort_values(ascending=False).to_dict(),
        "additivity": {
            "margin_rtol": MARGIN_RTOL,
            "margin_atol": MARGIN_ATOL,
            "max_absolute_margin_error": explanation.max_margin_error,
            "max_absolute_probability_error": float(np.max(np.abs(reconstructed_probabilities - probabilities))),
        },
        "examples": {
            outcome: {
                "row_index": int(validation.X.index[position]),
                "recorded_failure": int(validation.y.iloc[position]),
                "failure_probability": float(probabilities[position]),
                "alert": bool(probabilities[position] >= model.threshold),
                "base_margin": float(explanation.base_values[position]),
                "raw_margin": float(explanation.margins[position]),
                "shap_values": explanation.contributions.iloc[position].to_dict(),
            }
            for outcome, position in positions.items()
        },
    }


def write_plots(output: Path, importance: dict[str, float], examples: dict[str, dict]) -> None:
    global_figure = Figure(figsize=(7.8, 4.5), layout="constrained")
    axis = global_figure.subplots()
    axis.barh(list(importance)[::-1], list(importance.values())[::-1], color="#17657c")
    axis.set_title("XGBoost feature importance on AI4I validation")
    axis.set_xlabel("Mean absolute SHAP value (log-odds)")
    axis.grid(axis="x", alpha=0.22)
    axis.set_axisbelow(True)
    global_figure.savefig(output / "shap_importance.png", dpi=125)

    case_figure = Figure(figsize=(11.4, 4.3), layout="constrained")
    case_figure.suptitle("Signed contributions for three validation observations")
    axes = case_figure.subplots(1, 3, sharex=True, sharey=True)
    titles = {
        "detected_failure": "Detected failure",
        "alert_without_recorded_failure": "Alert without recorded failure",
        "missed_failure": "Missed failure",
    }
    features = list(importance)[::-1]
    for axis, (outcome, title) in zip(axes, titles.items(), strict=True):
        example = examples[outcome]
        values = [example["shap_values"][name] for name in features]
        colors = ["#17657c" if value >= 0 else "#b34e21" for value in values]
        axis.barh(features, values, color=colors)
        axis.axvline(0, color="#30373b", linewidth=0.8)
        axis.set_title(f"{title}\nScore {example['failure_probability']:.4f}")
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)
    case_figure.supxlabel("SHAP contribution to failure log-odds")
    case_figure.savefig(output / "shap_examples.png", dpi=125)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Finished and verified XGBoost MLflow run")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the original AI4I CSV")
    parser.add_argument("--store", type=Path, default=Path("mlruns"), help="Local MLflow store directory")
    parser.add_argument("--output", type=Path, help="Output directory for the report and plots")
    args = parser.parse_args()

    try:
        client = MlflowClient(tracking_uri=tracking_uri(args.store))
        run = client.get_run(args.run_id)
        if run.info.status != "FINISHED" or run.data.tags.get("model.verification") != "passed":
            raise ValueError("Choose a finished run that passed model artifact verification.")
        model, validation = load_run_validation(client, run, args.data)
        results = explain_validation(model, validation)
        report = {
            "run_id": args.run_id,
            "model_manifest_sha256": run.data.tags[MANIFEST_TAG],
            "dataset_sha256": run.data.params["dataset_sha256"],
            "git_commit": run.data.tags["mlflow.source.git.commit"],
            "split_seed": int(run.data.params["split_seed"]),
            **results,
        }
        output = args.output or (args.store / "explanations" / run.info.run_id)
        contents = json.dumps(report, indent=2, allow_nan=False)
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output) as pending:
            directory = Path(pending)
            write_plots(directory, results["mean_absolute_shap"], results["examples"])
            (directory / "summary.json").write_text(contents + "\n", encoding="utf-8")
            for filename in ("shap_importance.png", "shap_examples.png", "summary.json"):
                (directory / filename).replace(output / filename)
    except (OSError, ValueError, KeyError, MlflowException) as error:
        parser.error(str(error))

    print(contents)


if __name__ == "__main__":
    main()
