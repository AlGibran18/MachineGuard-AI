"""Export labeled feedback from one source with prediction and model lineage."""

import argparse
import csv
import hashlib
import json
import sqlite3
from pathlib import Path

from src.data.ai4i import DEFAULT_DATA_PATH
from src.features.schema import FEATURE_COLUMNS, TARGET_COLUMN
from src.monitoring.feedback import FeedbackStore, READINGS


METADATA = (
    "prediction_id", "predicted_at", "feedback_at", "feedback_source", "model_run_id", "model_version",
    "failure_probability", "decision_threshold", "alert",
)


def export_feedback(database: Path, source: str, destination: Path, *,
                    exclude_prediction_ids: set[str] | None = None,
                    exclude_predictors: set[tuple] | None = None) -> dict:
    if not database.is_file():
        raise ValueError("The prediction database is missing.")
    records = FeedbackStore(database).labeled(source)
    if not records:
        raise ValueError(f"No labeled {source} feedback is available to export.")
    excluded = 0
    if exclude_prediction_ids is not None or exclude_predictors is not None:
        ids = exclude_prediction_ids or set()
        predictors = exclude_predictors or set()
        count = len(records)
        records = [record for record in records if record.prediction_id not in ids
                   and tuple(getattr(record.readings, name) for name in READINGS) not in predictors]
        excluded = count - len(records)
        if not records:
            raise ValueError("No independent labeled feedback remains after exclusions.")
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
    result = {"path": str(destination), "rows": len(records), "feedback_source": source, "sha256": digest}
    if exclude_prediction_ids is not None or exclude_predictors is not None:
        result["excluded_rows"] = excluded
    return result


def main() -> None:
    from src.data.feedback_snapshots import DEFAULT_SNAPSHOT_STORE, load_snapshot_cohort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("mlruns/predictions.sqlite3"))
    parser.add_argument("--source", choices=("demo", "observed"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-snapshot-id", help="Exclude identities and predictors from a candidate's training snapshot")
    parser.add_argument("--snapshot-store", type=Path, default=DEFAULT_SNAPSHOT_STORE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    args = parser.parse_args()
    try:
        if args.exclude_snapshot_id:
            manifest, rows, ids = load_snapshot_cohort(args.snapshot_store, args.exclude_snapshot_id, args.data)
            if manifest["qualification"]["feedback_source"] != args.source:
                raise ValueError("The excluded snapshot belongs to a different feedback source.")
            result = export_feedback(args.database, args.source, args.output, exclude_prediction_ids=ids,
                                     exclude_predictors={row[:-1] for row in rows})
            result["excluded_snapshot_id"] = args.exclude_snapshot_id
        else:
            result = export_feedback(args.database, args.source, args.output)
    except (OSError, ValueError, sqlite3.Error, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
