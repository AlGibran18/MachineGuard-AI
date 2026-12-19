"""Register verified AI4I models and promote them using validation-only quality gates."""

import argparse
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.data.ai4i import BENCHMARK_DVC_MD5, BENCHMARK_SHA256, DEFAULT_DATA_PATH
from src.evaluate_final import FINAL_THRESHOLD
from src.features.preprocessing import DEFAULT_RANDOM_STATE
from src.models.artifacts import ARTIFACT_PATH, MANIFEST_TAG, load_run_validation, require_verified_run
from src.models.evaluation import FALSE_POSITIVE_BUDGET, evaluate_predictions
from src.track_experiment import tracking_uri


MODEL_NAME = "machineguard-ai4i-failure"
CHAMPION_ALIAS = "champion"
PREVIOUS_TAG = "machineguard.previous_champion"
EVIDENCE_TAG = "machineguard.latest_gate_evidence"


@contextmanager
def registry_lock(store: Path):
    """Serialize local CLI registry changes without locking MLflow's own database."""
    store.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(store / "registry-lock.db", timeout=30)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        yield


def assess_run(client: MlflowClient, run_id: str, dataset: Path) -> dict:
    run = client.get_run(run_id)
    require_verified_run(run)
    if (
        run.data.params.get("dataset_sha256") != BENCHMARK_SHA256
        or int(run.data.params["split_seed"]) != DEFAULT_RANDOM_STATE
        or run.data.tags.get("dataset.dvc_md5") != BENCHMARK_DVC_MD5
    ):
        raise ValueError("The run must use the original AI4I dataset and split seed.")

    model, validation = load_run_validation(client, run, dataset)
    if model.threshold != float(run.data.params["decision_threshold"]):
        raise ValueError("The run threshold differs from the verified model manifest.")
    classifier = model.pipeline.steps[-1][1]
    if isinstance(classifier, XGBClassifier):
        family = "xgboost"
    elif isinstance(classifier, LogisticRegression):
        family = "logistic-regression"
    else:
        raise ValueError("The registry supports the XGBoost and Logistic Regression benchmark pipelines.")

    return {
        "run_id": run_id,
        "source": f"{run.info.artifact_uri.rstrip('/')}/{ARTIFACT_PATH}",
        "manifest_sha256": run.data.tags[MANIFEST_TAG],
        "dataset_sha256": BENCHMARK_SHA256,
        "split_seed": DEFAULT_RANDOM_STATE,
        "git_commit": run.data.tags["mlflow.source.git.commit"],
        "model_family": family,
        "decision_threshold": model.threshold,
        "validation_observations": len(validation.y),
        "validation_failures": int(validation.y.sum()),
        "metrics": evaluate_predictions(validation.y, model.failure_probabilities, threshold=model.threshold),
    }


def promotion_failures(candidate: dict, champion: dict) -> list[str]:
    candidate_metrics, champion_metrics = candidate["metrics"], champion["metrics"]
    failures = []
    if candidate_metrics["average_precision"] + 1e-12 < champion_metrics["average_precision"]:
        failures.append("Validation Average Precision is below the champion.")
    if candidate_metrics["true_positives"] < champion_metrics["true_positives"]:
        failures.append("Validation detected failures are below the champion.")
    if candidate_metrics["false_positives"] > FALSE_POSITIVE_BUDGET:
        failures.append(f"Validation false alarms exceed the budget of {FALSE_POSITIVE_BUDGET}.")
    return failures


class ModelRegistry:
    def __init__(self, client: MlflowClient, dataset: Path):
        self.client = client
        self.dataset = dataset

    def registered_model(self):
        try:
            return self.client.get_registered_model(MODEL_NAME)
        except MlflowException as error:
            if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            return None

    def versions(self):
        return self.client.search_model_versions(f"name = '{MODEL_NAME}'")

    def champion_version(self) -> str | None:
        registered = self.registered_model()
        current = registered.aliases.get(CHAMPION_ALIAS) if registered else None
        return str(current) if current is not None else None

    def checked_version(self, number: str):
        model_version = self.client.get_model_version(MODEL_NAME, number)
        if model_version.status != "READY" or not model_version.run_id:
            raise ValueError("Choose a ready model version linked to an MLflow run.")
        assessment = assess_run(self.client, model_version.run_id, self.dataset)
        if (
            model_version.source != assessment["source"]
            or model_version.tags.get(MANIFEST_TAG) != assessment["manifest_sha256"]
        ):
            raise ValueError("The registry version no longer matches its verified run artifact.")
        return model_version, assessment

    def register(self, run_id: str) -> dict:
        assessment = assess_run(self.client, run_id, self.dataset)
        if self.registered_model() is None:
            self.client.create_registered_model(MODEL_NAME)
        for model_version in self.versions():
            if model_version.run_id == run_id:
                number = str(model_version.version)
                self.checked_version(number)
                return {"model": MODEL_NAME, "version": number, "run_id": run_id, "reused": True}
        model_version = self.client.create_model_version(
            MODEL_NAME, assessment["source"], run_id=run_id,
            tags={MANIFEST_TAG: assessment["manifest_sha256"], "model.family": assessment["model_family"]},
        )
        if model_version.status != "READY":
            raise ValueError("The model registry did not create a ready version.")
        return {"model": MODEL_NAME, "version": str(model_version.version), "run_id": run_id, "reused": False}

    def record_gate(self, number: str, report: dict) -> dict:
        report.update({
            "model": MODEL_NAME,
            "version": number,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "false_positive_budget": FALSE_POSITIVE_BUDGET,
            "evidence": f"evidence/registry/{uuid4().hex}.json",
        })
        self.client.log_dict(report["candidate"]["run_id"], report, report["evidence"])
        self.client.set_model_version_tag(MODEL_NAME, number, EVIDENCE_TAG, report["evidence"])
        return report

    def bootstrap(self, number: str) -> dict:
        if self.champion_version() is not None:
            raise ValueError("A champion already exists. Use the promotion gate.")
        _, candidate = self.checked_version(number)
        if candidate["model_family"] != "xgboost" or candidate["decision_threshold"] != FINAL_THRESHOLD:
            raise ValueError("Initialize the champion using the fixed XGBoost benchmark run.")
        if candidate["metrics"]["false_positives"] > FALSE_POSITIVE_BUDGET:
            raise ValueError("The initial champion exceeds the validation false-alarm budget.")
        report = self.record_gate(number, {"operation": "bootstrap", "decision": "eligible", "candidate": candidate})
        self.client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, number)
        return {**report, "champion": number}

    def promote(self, number: str) -> dict:
        return self.evaluate(number, promote=True)

    def evaluate(self, number: str, *, promote: bool = False) -> dict:
        current = self.champion_version()
        if current is None:
            raise ValueError("Initialize the champion before promoting candidates.")
        _, candidate = self.checked_version(number)
        if current == number:
            return {"model": MODEL_NAME, "version": number, "decision": "already_champion", "champion": current}
        _, champion = self.checked_version(current)
        failures = promotion_failures(candidate, champion)
        report = self.record_gate(number, {
            "operation": "promotion" if promote else "evaluation", "decision": "rejected" if failures else "eligible",
            "candidate": candidate, "compared_with": current, "champion_assessment": champion,
            "reasons": failures,
        })
        if promote and not failures:
            self.client.set_model_version_tag(MODEL_NAME, number, PREVIOUS_TAG, current)
            self.client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, number)
        return {**report, "champion": number if promote and not failures else current}

    def rollback(self) -> dict:
        current = self.champion_version()
        if current is None:
            raise ValueError("There is no champion to roll back.")
        version = self.client.get_model_version(MODEL_NAME, current)
        previous = version.tags.get(PREVIOUS_TAG)
        if not previous or previous == current:
            raise ValueError("The champion has no recorded previous version.")
        _, candidate = self.checked_version(previous)
        report = self.record_gate(previous, {
            "operation": "rollback", "decision": "eligible", "candidate": candidate, "replaced_version": current,
        })
        self.client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, previous)
        return {**report, "champion": previous}

    def status(self) -> dict:
        registered = self.registered_model()
        return {
            "model": MODEL_NAME,
            "champion": self.champion_version(),
            "versions": [
                {"version": str(model.version), "run_id": model.run_id, "status": model.status, "tags": model.tags}
                for model in self.versions()
            ] if registered else [],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path("mlruns"), help="Local MLflow store directory")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Original AI4I CSV")
    subcommands = parser.add_subparsers(dest="operation", required=True)
    subcommands.add_parser("register", help="Register a verified model run").add_argument("--run-id", required=True)
    for operation in ("bootstrap", "evaluate", "promote"):
        subcommands.add_parser(operation).add_argument("--version", required=True)
    subcommands.add_parser("rollback", help="Restore the recorded previous champion")
    subcommands.add_parser("status", help="List registered versions and the current champion")
    args = parser.parse_args()

    try:
        with registry_lock(args.store):
            registry = ModelRegistry(MlflowClient(tracking_uri=tracking_uri(args.store)), args.data)
            if args.operation == "register":
                result = registry.register(args.run_id)
            elif args.operation in ("bootstrap", "evaluate", "promote"):
                result = getattr(registry, args.operation)(args.version)
            else:
                result = getattr(registry, args.operation)()
    except (OSError, ValueError, KeyError, MlflowException, sqlite3.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    if result.get("decision") == "rejected":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
