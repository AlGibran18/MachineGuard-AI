"""Persist successful predictions and their independently supplied outcome labels."""

import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from src.api.schemas import (
    AnomalyResponse, FeedbackRequest, PredictionHistory, PredictionRecord, PredictionRequest, PredictionResponse,
    QualityGroup, QualityReport,
)
from src.models.evaluation import evaluate_predictions


class PredictionNotFound(LookupError):
    pass


class FeedbackConflict(ValueError):
    pass


READINGS = tuple(PredictionRequest.model_fields)
# Added after the first releases. Older rows and plain /predict requests have no anomaly result.
ANOMALY_COLUMNS = {
    "anomaly_score": "REAL", "is_anomaly": "INTEGER CHECK (is_anomaly IN (0, 1))", "anomaly_threshold": "REAL",
    "detector_version": "TEXT", "detector_run_id": "TEXT",
}
ANOMALY_FILTERS = {"flagged": "is_anomaly = 1", "in_range": "is_anomaly = 0", "not_checked": "is_anomaly IS NULL"}
OUTCOME_FILTERS = {
    "missing": "actual_failure IS NULL", "recorded": "actual_failure IS NOT NULL",
    "failure": "actual_failure = 1", "no_failure": "actual_failure = 0",
}


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def prediction_record(row: sqlite3.Row) -> PredictionRecord:
    data = dict(row)
    data["readings"] = {name: data.pop(name) for name in READINGS}
    data["alert"] = bool(data["alert"])
    if data.get("is_anomaly") is not None:
        data["is_anomaly"] = bool(data["is_anomaly"])
    return PredictionRecord.model_validate(data, strict=True)


class FeedbackStore:
    def __init__(self, path: Path):
        self.path = path

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    predicted_at TEXT NOT NULL,
                    machine_type TEXT NOT NULL,
                    air_temperature_k REAL NOT NULL,
                    process_temperature_k REAL NOT NULL,
                    rotational_speed_rpm INTEGER NOT NULL,
                    torque_nm REAL NOT NULL,
                    tool_wear_min INTEGER NOT NULL,
                    failure_probability REAL NOT NULL CHECK (failure_probability BETWEEN 0 AND 1),
                    alert INTEGER NOT NULL CHECK (alert IN (0, 1)),
                    decision_threshold REAL NOT NULL CHECK (decision_threshold BETWEEN 0 AND 1),
                    model_run_id TEXT NOT NULL,
                    model_version TEXT,
                    actual_failure INTEGER CHECK (actual_failure IN (0, 1)),
                    feedback_source TEXT CHECK (feedback_source IN ('demo', 'observed')),
                    feedback_at TEXT,
                    CHECK (alert = (failure_probability >= decision_threshold)),
                    CHECK ((actual_failure IS NULL AND feedback_source IS NULL AND feedback_at IS NULL)
                        OR (actual_failure IS NOT NULL AND feedback_source IS NOT NULL AND feedback_at IS NOT NULL))
                )
            """)
            connection.execute("BEGIN IMMEDIATE")
            existing = {row["name"] for row in connection.execute("PRAGMA table_info(predictions)")}
            for name, definition in ANOMALY_COLUMNS.items():
                if name not in existing:
                    connection.execute(f"ALTER TABLE predictions ADD COLUMN {name} {definition}")
            connection.execute("CREATE INDEX IF NOT EXISTS predictions_time ON predictions(predicted_at, prediction_id)")

    def record(
        self, readings: PredictionRequest, prediction: PredictionResponse, anomaly: AnomalyResponse | None = None,
    ) -> PredictionResponse:
        result = prediction.model_copy(update={"prediction_id": uuid4().hex, "predicted_at": utc_timestamp()})
        with closing(self.connect()) as connection, connection:
            connection.execute("""
                INSERT INTO predictions (
                    prediction_id, predicted_at, machine_type, air_temperature_k, process_temperature_k,
                    rotational_speed_rpm, torque_nm, tool_wear_min, failure_probability, alert,
                    decision_threshold, model_run_id, model_version, anomaly_score, is_anomaly,
                    anomaly_threshold, detector_version, detector_run_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                result.prediction_id, result.predicted_at, *(getattr(readings, name) for name in READINGS),
                result.failure_probability, int(result.alert), result.decision_threshold, result.model_run_id,
                result.model_version, *((
                    anomaly.anomaly_score, int(anomaly.is_anomaly), anomaly.anomaly_threshold, anomaly.detector_version,
                    anomaly.detector_run_id,
                ) if anomaly else (None,) * len(ANOMALY_COLUMNS)),
            ))
        return result

    def history(
        self, limit: int, offset: int, *, alert: bool | None = None, anomaly: str | None = None, outcome: str | None = None,
        date_from: date | None = None, date_to: date | None = None, model_run_id: str | None = None,
    ) -> PredictionHistory:
        """Return the newest matching predictions. The dates are inclusive and use UTC."""
        conditions, values = [], []
        for condition, value in (
            ("alert = ?", None if alert is None else int(alert)),
            ("substr(predicted_at, 1, 10) >= ?", date_from and date_from.isoformat()),
            ("substr(predicted_at, 1, 10) <= ?", date_to and date_to.isoformat()),
            ("model_run_id = ?", model_run_id),
        ):
            if value is not None:
                conditions.append(condition)
                values.append(value)
        conditions += [filters[name] for filters, name in ((ANOMALY_FILTERS, anomaly), (OUTCOME_FILTERS, outcome)) if name]
        where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN")
            total = connection.execute(f"SELECT COUNT(*) FROM predictions{where}", values).fetchone()[0]
            rows = connection.execute(
                f"SELECT * FROM predictions{where} ORDER BY predicted_at DESC, prediction_id DESC LIMIT ? OFFSET ?",
                (*values, limit, offset),
            ).fetchall()
        return PredictionHistory(total=total, limit=limit, offset=offset, items=[prediction_record(row) for row in rows])

    def get(self, prediction_id: str) -> PredictionRecord:
        with closing(self.connect()) as connection:
            row = connection.execute("SELECT * FROM predictions WHERE prediction_id = ?", (prediction_id,)).fetchone()
        if row is None:
            raise PredictionNotFound("Prediction ID was not found.")
        return prediction_record(row)

    def label(self, prediction_id: str, feedback: FeedbackRequest) -> PredictionRecord:
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM predictions WHERE prediction_id = ?", (prediction_id,)).fetchone()
            if row is None:
                raise PredictionNotFound("Prediction ID was not found.")
            if row["actual_failure"] is not None:
                if (row["actual_failure"], row["feedback_source"]) != (feedback.actual_failure, feedback.feedback_source):
                    raise FeedbackConflict("A different outcome has already been recorded for this prediction.")
                return prediction_record(row)
            connection.execute("""
                UPDATE predictions SET actual_failure = ?, feedback_source = ?, feedback_at = ?
                WHERE prediction_id = ?
            """, (feedback.actual_failure, feedback.feedback_source, utc_timestamp(), prediction_id))
            row = connection.execute("SELECT * FROM predictions WHERE prediction_id = ?", (prediction_id,)).fetchone()
        return prediction_record(row)

    def labeled(self, source: str) -> list[PredictionRecord]:
        with closing(self.connect()) as connection:
            rows = connection.execute("""
                SELECT * FROM predictions WHERE actual_failure IS NOT NULL AND feedback_source = ?
                ORDER BY predicted_at, prediction_id
            """, (source,)).fetchall()
        return [prediction_record(row) for row in rows]

    def quality(self) -> QualityReport:
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN")
            total = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            rows = connection.execute("SELECT * FROM predictions WHERE actual_failure IS NOT NULL ORDER BY predicted_at, prediction_id").fetchall()
        groups = {}
        for row in rows:
            key = (row["model_run_id"], row["model_version"], row["feedback_source"], row["decision_threshold"])
            groups.setdefault(key, []).append(row)

        evaluations = []
        for (run_id, version, source, threshold), records in groups.items():
            labels = pd.Series([row["actual_failure"] for row in records], dtype=int)
            probabilities = np.array([row["failure_probability"] for row in records], dtype=float)
            if labels.nunique() == 2:
                metrics = evaluate_predictions(labels, probabilities, threshold=threshold)
                status = "evaluated"
            else:
                metrics = {"average_precision": None, "roc_auc": None, "precision": None, "recall": None, "f1": None}
                for name, actual, alert in (
                    ("true_negatives", 0, False), ("false_positives", 0, True),
                    ("false_negatives", 1, False), ("true_positives", 1, True),
                ):
                    metrics[name] = sum(row["actual_failure"] == actual and bool(row["alert"]) == alert for row in records)
                status = "insufficient_classes"
            evaluations.append(QualityGroup(
                model_run_id=run_id, model_version=version, feedback_source=source, decision_threshold=threshold,
                observations=len(records), failures=int(labels.sum()), status=status, metrics=metrics,
            ))
        return QualityReport(total_predictions=total, labeled_predictions=len(rows), unlabeled_predictions=total-len(rows), groups=evaluations)
