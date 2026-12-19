"""Create and reopen content-addressed, qualified feedback snapshots."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data.ai4i import BENCHMARK_SHA256
from src.validate_feedback import inspect_feedback_cohort


DEFAULT_SNAPSHOT_STORE = Path("feedback/snapshots")
SNAPSHOT_FORMAT = 1


def assess_snapshot(content: bytes, benchmark: Path, expected_sha256: str | None = None):
    manifest, rows, _ = assess_snapshot_cohort(content, benchmark, expected_sha256)
    return manifest, rows


def assess_snapshot_cohort(content: bytes, benchmark: Path, expected_sha256: str | None = None):
    report, rows, ids = inspect_feedback_cohort(content, benchmark, expected_sha256=expected_sha256)
    coverage = report["review_minimums"]
    if (report["distinct_predictors"] < coverage["distinct_rows"]
            or min(report["distinct_predictors_per_class"].values()) < coverage["distinct_rows_per_class"]):
        raise ValueError("Feedback has insufficient distinct rows or class coverage.")
    if report["conflicting_predictor_groups"] or report["benchmark_overlap_rows"]:
        raise ValueError("Resolve conflicting outcomes and benchmark overlap before versioning feedback.")
    manifest = {
        "format": SNAPSHOT_FORMAT,
        "snapshot_id": report["sha256"],
        "benchmark_sha256": BENCHMARK_SHA256,
        "qualification": report,
    }
    return manifest, rows, ids


def load_snapshot(store: Path, snapshot_id: str, benchmark: Path) -> tuple[dict, list[tuple]]:
    manifest, rows, _ = load_snapshot_cohort(store, snapshot_id, benchmark)
    return manifest, rows


def load_snapshot_cohort(store: Path, snapshot_id: str, benchmark: Path) -> tuple[dict, list[tuple], set[str]]:
    if not re.fullmatch(r"[a-f0-9]{64}", snapshot_id):
        raise ValueError("A snapshot ID must be a lowercase SHA-256 digest.")
    directory = store / snapshot_id
    manifest, rows, ids = assess_snapshot_cohort((directory / "feedback.csv").read_bytes(), benchmark, snapshot_id)
    recorded = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if recorded != manifest:
        raise ValueError("The snapshot manifest differs from the verified feedback.")
    return manifest, rows, ids


def create_snapshot(export: Path, store: Path, benchmark: Path, *, expected_sha256: str | None = None) -> dict:
    """Keep the original export bytes and manifest together; never replace an existing version."""
    content = export.read_bytes()
    manifest, _ = assess_snapshot(content, benchmark, expected_sha256)
    snapshot_id = manifest["snapshot_id"]
    store.mkdir(parents=True, exist_ok=True)
    destination = store / snapshot_id
    if not destination.exists():
        with TemporaryDirectory(dir=store, prefix=".snapshot-") as temporary:
            staged = Path(temporary) / "version"
            staged.mkdir()
            (staged / "feedback.csv").write_bytes(content)
            (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            try:
                staged.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
    verified, _ = load_snapshot(store, snapshot_id, benchmark)
    return verified
