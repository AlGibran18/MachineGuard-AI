"""Resolve an approved feedback model into a verified, pinned staging selection."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.api.schemas import PredictionRequest
from src.approve_feedback import governance_experiment, journal, reverify_selection, validate_alias
from src.data.ai4i import DEFAULT_DATA_PATH
from src.data.feedback_snapshots import DEFAULT_SNAPSHOT_STORE
from src.evaluate_shadow import score_observation
from src.model_registry import registry_lock
from src.models.artifacts import MANIFEST_TAG, ModelArtifact
from src.models.deployment import resolve_champion
from src.models.feedback_artifacts import load_feedback_candidate
from src.models.shadow_evidence import evidence_digest
from src.track_experiment import tracking_uri
from src.train_feedback import MODEL_NAMES, MODEL_PATH, PROTOCOL


def validate_source(source: str, allow_demo: bool) -> None:
    if source not in MODEL_NAMES or (source == "demo") != allow_demo:
        raise ValueError("Use --allow-demo only for an isolated demo staging deployment.")


def current_approval(client: MlflowClient, store: Path, source: str) -> dict:
    experiment = governance_experiment(client, store, source, create=False)
    _, history, pending = journal(client, experiment, source)
    selection = history[-1]["after"] if history else None
    if pending or selection is None:
        raise ValueError("A completed approved selection is required for staging.")
    validate_alias(client, source, selection)
    proof = selection["proof"]
    if (proof["decision"] != "eligible_for_review" or proof["feedback_source"] != source
            or proof["challenger"]["registry_model"] != MODEL_NAMES[source]):
        raise ValueError("The approval proof does not identify an eligible candidate for this source.")
    return selection


def staging_identity(selection: dict) -> dict:
    challenger = selection["proof"]["challenger"]
    return {"model_run_id": challenger["run_id"], "model_version": challenger["version"],
            "registry_model": challenger["registry_model"], "model_source": selection["proof"]["feedback_source"],
            "approval_run_id": selection["approval_run_id"], "deployment_id": evidence_digest(selection)}


def load_approved_model(store: Path, snapshots: Path, benchmark: Path, source: str,
                        *, expected: dict | None = None, allow_demo: bool = False) -> tuple[dict, ModelArtifact]:
    validate_source(source, allow_demo)
    if not (store / "tracking.db").is_file():
        raise ValueError("The staging registry tracking database is missing.")
    store = store.resolve()
    with registry_lock(store):
        client = MlflowClient(tracking_uri=tracking_uri(store))
        selection = current_approval(client, store, source)
        if expected is not None and expected != selection:
            raise ValueError("The pinned staging selection no longer matches the approved alias and journal.")
        reverify_selection(client, source, selection, snapshots, benchmark)
        candidate = load_feedback_candidate(client, source, selection["proof"]["challenger"]["version"], snapshots, benchmark)
        if candidate.identity != selection["proof"]["challenger"]:
            raise ValueError("The loaded feedback artifact differs from the approved candidate.")
        return selection, candidate.artifact


def verify_live_approval(client: MlflowClient, store: Path, source: str, selection: dict) -> None:
    """Check a pinned in-memory model under the same registry lock as approval mutations."""
    if current_approval(client, store, source) != selection:
        raise ValueError("The active approval changed. Prepare a new staging deployment.")
    verify_model_binding(client, source, selection)


def verify_model_binding(client: MlflowClient, source: str, selection: dict) -> None:
    """Check the pinned benchmark and feedback model, independently of an alias's lifecycle."""
    proof = selection["proof"]
    champion = resolve_champion(client)
    champion_run = client.get_run(champion.run_id)
    if (any(proof["champion"].get(key) != value for key, value in asdict(champion).items())
            or proof["champion"]["manifest_sha256"] != champion_run.data.tags.get(MANIFEST_TAG)):
        raise ValueError("The benchmark champion changed. A fresh independent evaluation is required.")
    challenger = proof["challenger"]
    version = client.get_model_version(MODEL_NAMES[source], challenger["version"])
    run = client.get_run(challenger["run_id"])
    if (version.status != "READY" or version.run_id != challenger["run_id"]
            or version.source != f"{run.info.artifact_uri.rstrip('/')}/{MODEL_PATH}"
            or version.tags.get("dataset.sha256") != challenger["training_snapshot_id"]
            or version.tags.get("evaluation.scope") != PROTOCOL or run.info.status != "FINISHED"
            or run.data.tags.get("feedback.gate") != "eligible"):
        raise ValueError("The staged candidate is no longer bound to its verified run.")


def prepare_staging(store: Path, snapshots: Path, benchmark: Path, source: str, *,
                    allow_demo: bool = False, expected: dict | None = None) -> dict:
    selection, artifact = load_approved_model(store, snapshots, benchmark, source, expected=expected, allow_demo=allow_demo)
    return deployment_probe(selection, staging_identity(selection), artifact)


def deployment_probe(selection: dict, identity: dict, artifact: ModelArtifact) -> dict:
    # A fixed artificial observation makes the rollout check reproducible without exporting feedback rows.
    probe = PredictionRequest(machine_type="L", air_temperature_k=300.0, process_temperature_k=310.0,
                              rotational_speed_rpm=1500, torque_nm=40.0, tool_wear_min=100)
    probability = score_observation(artifact, probe.to_model_input())
    return {"selection": selection, "identity": identity, "probe": probe.model_dump(),
            "expected": {"failure_probability": probability, "alert": probability >= artifact.threshold,
                         "decision_threshold": artifact.threshold}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=tuple(MODEL_NAMES), required=True)
    parser.add_argument("--allow-demo", action="store_true")
    parser.add_argument("--store", type=Path, default=Path("mlruns"))
    parser.add_argument("--snapshot-store", type=Path, default=DEFAULT_SNAPSHOT_STORE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--selection", help="Reverify this exact recorded staging selection")
    args = parser.parse_args()
    try:
        expected = json.loads(args.selection) if args.selection else None
        report = prepare_staging(args.store, args.snapshot_store, args.data, args.source,
                                 allow_demo=args.allow_demo, expected=expected)
    except (OSError, ValueError, KeyError, TypeError, csv.Error, MlflowException) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
