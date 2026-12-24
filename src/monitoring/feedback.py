"""Persist successful predictions and their independently supplied outcome labels."""

import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from src.api.schemas import (
    AnomalyResponse, FeedbackRequest, MachinePoint, MachineStatus, PredictionHistory, PredictionRecord, PredictionRequest,
    PredictionResponse, QualityGroup, QualityReport,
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
# Rows stored before these columns existed have no source.
ORIGIN_COLUMNS = {
    "source": "TEXT CHECK (source IN ('api', 'manual', 'csv', 'simulator'))", "machine_id": "TEXT",
}
COLUMNS = (
    "prediction_id", "predicted_at", *READINGS, "failure_probability", "alert", "decision_threshold", "model_run_id",
    "model_version", *ANOMALY_COLUMNS, *ORIGIN_COLUMNS,
)
# A simulator can run for weeks. Older simulated rows are removed unless they have a recorded outcome.
SIMULATED_ROWS = 20_000
PRUNE_INTERVAL = 100
MACHINES = 24
TREND_POINTS = 60
# A longer pause starts a new trend, so readings from an earlier run do not stretch the chart.
TREND_WINDOW = timedelta(hours=1)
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
            for name, definition in {**ANOMALY_COLUMNS, **ORIGIN_COLUMNS}.items():
                if name not in existing:
                    connection.execute(f"ALTER TABLE predictions ADD COLUMN {name} {definition}")
            connection.execute("CREATE INDEX IF NOT EXISTS predictions_time ON predictions(predicted_at, prediction_id)")
            connection.execute("CREATE INDEX IF NOT EXISTS predictions_machine ON predictions(source, machine_id, predicted_at)")

    def record(
        self, readings: PredictionRequest, prediction: PredictionResponse, anomaly: AnomalyResponse | None = None,
        source: str = "api", machine_id: str | None = None,
    ) -> PredictionResponse:
        return self.record_many([(readings, prediction, anomaly, machine_id)], source)[0]

    def record_many(
        self, results: list[tuple[PredictionRequest, PredictionResponse, AnomalyResponse | None, str | None]], source: str,
    ) -> list[PredictionResponse]:
        """Store all results or none of them."""
        stored = [prediction.model_copy(update={"prediction_id": uuid4().hex, "predicted_at": utc_timestamp()})
                  for _, prediction, _, _ in results]
        rows = [(
            result.prediction_id, result.predicted_at, *(getattr(readings, name) for name in READINGS),
            result.failure_probability, int(result.alert), result.decision_threshold, result.model_run_id, result.model_version,
            *((
                anomaly.anomaly_score, int(anomaly.is_anomaly), anomaly.anomaly_threshold, anomaly.detector_version,
                anomaly.detector_run_id,
            ) if anomaly else (None,) * len(ANOMALY_COLUMNS)), source, machine_id,
        ) for result, (readings, _, anomaly, machine_id) in zip(stored, results, strict=True)]
        statement = f"INSERT INTO predictions ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})"
        with closing(self.connect()) as connection, connection:
            for row in rows:
                last = connection.execute(statement, row).lastrowid
            if source == "simulator" and last % PRUNE_INTERVAL == 0:
                connection.execute("""
                    DELETE FROM predictions WHERE source = 'simulator' AND actual_failure IS NULL AND predicted_at < (
                        SELECT predicted_at FROM predictions WHERE source = 'simulator'
                        ORDER BY predicted_at DESC LIMIT 1 OFFSET ?)
                """, (SIMULATED_ROWS,))
        return stored

    def history(
        self, limit: int, offset: int, *, alert: bool | None = None, anomaly: str | None = None, outcome: str | None = None,
        date_from: date | None = None, date_to: date | None = None, model_run_id: str | None = None,
        source: str | None = None, machine_id: str | None = None,
    ) -> PredictionHistory:
        """Return the newest matching predictions. The dates are inclusive and use UTC."""
        conditions, values = [], []
        for condition, value in (
            ("alert = ?", None if alert is None else int(alert)),
            ("substr(predicted_at, 1, 10) >= ?", date_from and date_from.isoformat()),
            ("substr(predicted_at, 1, 10) <= ?", date_to and date_to.isoformat()),
            ("model_run_id = ?", model_run_id),
            ("source = ?", source),
            ("machine_id = ?", machine_id),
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

    def machines(self) -> list[MachineStatus]:
        """Return the simulated machines with the newest predictions, ordered by name."""
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN")
            names = [row["machine_id"] for row in connection.execute("""
                SELECT machine_id, MAX(predicted_at) AS latest FROM predictions
                WHERE source = 'simulator' AND machine_id IS NOT NULL GROUP BY machine_id ORDER BY latest DESC LIMIT ?
            """, (MACHINES,))]
            groups = {name: connection.execute("""
                SELECT * FROM predictions WHERE source = 'simulator' AND machine_id = ?
                ORDER BY predicted_at DESC, prediction_id DESC LIMIT ?
            """, (name, TREND_POINTS)).fetchall() for name in sorted(names)}
        machines = []
        for name, rows in groups.items():
            records = [prediction_record(row) for row in rows]
            start = datetime.fromisoformat(records[0].predicted_at) - TREND_WINDOW
            machines.append(MachineStatus(machine_id=name, latest=records[0], trend=[
                MachinePoint(predicted_at=item.predicted_at, failure_probability=item.failure_probability, alert=item.alert,
                             is_anomaly=item.is_anomaly)
                for item in reversed(records) if datetime.fromisoformat(item.predicted_at) >= start
            ]))
        return machines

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
            if row["source"] == "simulator" and feedback.feedback_source != "demo":
                raise FeedbackConflict("Simulated readings accept only demo outcomes.")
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
