"""Qualify an exported feedback dataset for a future training-data review."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path

from src.api.schemas import PredictionRequest
from src.data.ai4i import BENCHMARK_SHA256, DEFAULT_DATA_PATH
from src.data.validation import load_dataset
from src.export_feedback import METADATA, READINGS
from src.features.schema import FEATURE_COLUMNS, TARGET_COLUMN


DEFAULT_MIN_ROWS = 100
DEFAULT_MIN_PER_CLASS = 10


def parse_feedback_row(row: dict[str, str]) -> tuple[tuple, int]:
    if None in row or any(value is None for value in row.values()):
        raise ValueError("The row has missing or extra fields.")
    readings = PredictionRequest.model_validate({
        name: row[column] if name == "machine_type" else (
            int(row[column]) if name in ("rotational_speed_rpm", "tool_wear_min") else float(row[column])
        ) for name, column in zip(READINGS, FEATURE_COLUMNS, strict=True)
    })
    if row[TARGET_COLUMN] not in ("0", "1"):
        raise ValueError("The outcome must be a binary integer.")
    if row["feedback_source"] not in ("demo", "observed"):
        raise ValueError("The feedback source is invalid.")
    for key in ("prediction_id", "model_run_id"):
        if not re.fullmatch(r"[a-f0-9]{32}", row[key]):
            raise ValueError(f"Invalid {key}.")
    if row["model_version"] and not re.fullmatch(r"[1-9][0-9]*", row["model_version"]):
        raise ValueError("Invalid registry model version.")
    predicted = datetime.fromisoformat(row["predicted_at"])
    labeled = datetime.fromisoformat(row["feedback_at"])
    if predicted.utcoffset() != timedelta(0) or labeled.utcoffset() != timedelta(0) or labeled < predicted:
        raise ValueError("The prediction and feedback timestamps must be UTC and in chronological order.")
    probability, threshold = float(row["failure_probability"]), float(row["decision_threshold"])
    if not (0 <= probability <= 1 and 0 <= threshold <= 1) or row["alert"] != str(probability >= threshold):
        raise ValueError("The recorded prediction score, threshold, or alert is inconsistent.")
    return tuple(getattr(readings, name) for name in READINGS), int(row[TARGET_COLUMN])


def qualify_feedback(
    path: Path, benchmark: Path, *, expected_sha256: str | None = None,
    min_rows: int = DEFAULT_MIN_ROWS, min_per_class: int = DEFAULT_MIN_PER_CLASS,
) -> dict:
    report, _ = inspect_feedback(path.read_bytes(), benchmark, expected_sha256=expected_sha256,
                                 min_rows=min_rows, min_per_class=min_per_class)
    return report


def inspect_feedback(
    content: bytes, benchmark: Path, *, expected_sha256: str | None = None,
    min_rows: int = DEFAULT_MIN_ROWS, min_per_class: int = DEFAULT_MIN_PER_CLASS,
) -> tuple[dict, list[tuple]]:
    """Review the exact bytes and return canonical distinct predictor/outcome rows."""
    report, rows, _ = inspect_feedback_cohort(content, benchmark, expected_sha256=expected_sha256,
                                                min_rows=min_rows, min_per_class=min_per_class)
    return report, rows


def inspect_feedback_cohort(
    content: bytes, benchmark: Path, *, expected_sha256: str | None = None,
    min_rows: int = DEFAULT_MIN_ROWS, min_per_class: int = DEFAULT_MIN_PER_CLASS,
) -> tuple[dict, list[tuple], set[str]]:
    """Include verified prediction identities for cross-snapshot overlap checks."""
    if min_rows < 2 or min_per_class < 1:
        raise ValueError("Minimum row and class coverage must be positive, with at least two rows.")
    data, benchmark_digest = load_dataset(benchmark)
    if benchmark_digest != BENCHMARK_SHA256:
        raise ValueError("Feedback review requires the original AI4I benchmark for overlap checks.")
    reference = set(data.loc[:, list(FEATURE_COLUMNS)].itertuples(index=False, name=None))
    digest = hashlib.sha256(content).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("The feedback export SHA-256 differs from the expected checksum.")

    reader = csv.DictReader(StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    if reader.fieldnames != [*FEATURE_COLUMNS, TARGET_COLUMN, *METADATA]:
        raise ValueError("The CSV schema differs from the MachineGuard feedback export.")
    ids, sources = set(), set()
    counts = Counter()
    features = defaultdict(set)
    overlaps = 0
    for row in reader:
        try:
            inputs, label = parse_feedback_row(row)
            if row["prediction_id"] in ids:
                raise ValueError("Duplicate prediction ID.")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid feedback row {reader.line_num}. {error}") from error
        ids.add(row["prediction_id"])
        sources.add(row["feedback_source"])
        counts[label] += 1
        features[inputs].add(label)
        overlaps += int(inputs in reference)

    if len(sources) > 1:
        raise ValueError("Export and review demo and observed feedback separately.")
    source = next(iter(sources), None)
    unique_counts = {label: sum(label in labels for labels in features.values()) for label in (0, 1)}
    conflicts = sum(len(labels) > 1 for labels in features.values())
    reasons = []
    if len(features) < min_rows or min(unique_counts.values()) < min_per_class:
        reasons.append("Distinct predictor rows or per-class coverage are below the review minimums.")
    if source == "demo":
        reasons.append("Demo feedback is reserved for demonstration.")
    if overlaps:
        reasons.append("Exact predictor matches with the AI4I benchmark require leakage review.")
    if conflicts:
        reasons.append("Identical predictor rows have different outcomes and require review.")

    report = {
        "sha256": digest, "feedback_source": source, "observations": len(ids),
        "class_counts": {str(label): counts[label] for label in (0, 1)},
        "distinct_predictors": len(features), "duplicate_predictor_rows": len(ids) - len(features),
        "distinct_predictors_per_class": {str(label): unique_counts[label] for label in (0, 1)},
        "conflicting_predictor_groups": conflicts, "benchmark_overlap_rows": overlaps,
        "review_minimums": {"distinct_rows": min_rows, "distinct_rows_per_class": min_per_class},
        "status": "ready_for_review" if source == "observed" and not reasons else "review_required",
        "reasons": reasons,
    }
    rows = [(*inputs, label) for inputs, labels in sorted(features.items()) for label in sorted(labels)]
    return report, rows, ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feedback", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Original AI4I benchmark")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--min-rows", type=int, default=DEFAULT_MIN_ROWS)
    parser.add_argument("--min-per-class", type=int, default=DEFAULT_MIN_PER_CLASS)
    args = parser.parse_args()
    try:
        report = qualify_feedback(args.feedback, args.data, expected_sha256=args.expected_sha256,
                                  min_rows=args.min_rows, min_per_class=args.min_per_class)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
