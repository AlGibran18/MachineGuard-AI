"""Export labeled feedback from one source with prediction and model lineage."""

import argparse
import csv
import hashlib
import json
import sqlite3
from pathlib import Path

from src.features.schema import FEATURE_COLUMNS, TARGET_COLUMN
from src.monitoring.feedback import FeedbackStore, READINGS


METADATA = (
    "prediction_id", "predicted_at", "feedback_at", "feedback_source", "model_run_id", "model_version",
    "failure_probability", "decision_threshold", "alert",
)


def export_feedback(database: Path, source: str, destination: Path) -> dict:
    if not database.is_file():
        raise ValueError("The prediction database is missing.")
    records = FeedbackStore(database).labeled(source)
    if not records:
        raise ValueError(f"No labeled {source} feedback is available to export.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="") as file:
        try:
            writer = csv.writer(file)
            writer.writerow((*FEATURE_COLUMNS, TARGET_COLUMN, *METADATA))
            for record in records:
                writer.writerow((
                    *(getattr(record.readings, name) for name in READINGS), record.actual_failure,
                    *(getattr(record, name) for name in METADATA),
                ))
        except Exception:
            file.close()
            destination.unlink(missing_ok=True)
            raise
    with destination.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"path": str(destination), "rows": len(records), "feedback_source": source, "sha256": digest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("mlruns/predictions.sqlite3"))
    parser.add_argument("--source", choices=("demo", "observed"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = export_feedback(args.database, args.source, args.output)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
