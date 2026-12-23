"""Pin a registry version and its verified model run for deployment."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Run

from src.model_registry import CHAMPION_ALIAS, EVIDENCE_TAG, MODEL_NAME
from src.models.artifacts import ARTIFACT_PATH, MANIFEST_TAG, require_verified_run


EVIDENCE_PATH = r"evidence/registry/[a-f0-9]{32}\.json"


@dataclass(frozen=True)
class ModelSelection:
    run_id: str
    model_version: str | None = None
    gate_evidence: str | None = None

    def __post_init__(self):
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ValueError("A model run ID is required.")
        if self.model_version is not None or self.gate_evidence is not None:
            if (
                not re.fullmatch(r"[a-f0-9]{32}", self.run_id)
                or not isinstance(self.model_version, str)
                or not re.fullmatch(r"[1-9][0-9]*", self.model_version)
                or not isinstance(self.gate_evidence, str)
                or not re.fullmatch(EVIDENCE_PATH, self.gate_evidence)
            ):
                raise ValueError("A registry selection requires a run ID, model version, and gate evidence path.")

    def to_text(self) -> str:
        return json.dumps(asdict(self)) if self.model_version is not None else self.run_id

    @classmethod
    def from_text(cls, text: str):
        value = text.strip()
        if value.startswith("{"):
            return cls(**json.loads(value))
        return cls(value)


def verify_registry_binding(client: MlflowClient, selection: ModelSelection, run: Run) -> None:
    if selection.model_version is None:
        return
    require_verified_run(run)
    version = client.get_model_version(MODEL_NAME, selection.model_version)
    source = f"{run.info.artifact_uri.rstrip('/')}/{ARTIFACT_PATH}"
    manifest = run.data.tags.get(MANIFEST_TAG)
    if (
        version.status != "READY"
        or version.run_id != selection.run_id
        or run.info.run_id != selection.run_id
        or version.source != source
        or not manifest
        or version.tags.get(MANIFEST_TAG) != manifest
    ):
        raise ValueError("The registry version does not match the verified model run.")

    evidence = Path(client.download_artifacts(selection.run_id, selection.gate_evidence))
    report = json.loads(evidence.read_text(encoding="utf-8"))
    candidate = report["candidate"]
    if (
        report.get("model") != MODEL_NAME
        or str(report.get("version")) != selection.model_version
        or report.get("decision") != "eligible"
        or report.get("operation") not in ("bootstrap", "promotion", "rollback")
        or report.get("evidence") != selection.gate_evidence
        or candidate.get("run_id") != selection.run_id
        or candidate.get("manifest_sha256") != manifest
        or candidate.get("source") != source
        or candidate.get("git_commit") != run.data.tags.get("mlflow.source.git.commit")
        or candidate.get("dataset_sha256") != run.data.params.get("dataset_sha256")
        or candidate.get("split_seed") != int(run.data.params["split_seed"])
        or candidate.get("decision_threshold") != float(run.data.params["decision_threshold"])
    ):
        raise ValueError("The registry selection does not have matching eligible gate evidence.")


def resolve_champion(client: MlflowClient) -> ModelSelection:
    version = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    if not version.run_id or not version.tags.get(EVIDENCE_TAG):
        raise ValueError("The champion has no recorded model run or eligible gate evidence.")
    selection = ModelSelection(version.run_id, str(version.version), version.tags[EVIDENCE_TAG])
    verify_registry_binding(client, selection, client.get_run(selection.run_id))
    return selection
