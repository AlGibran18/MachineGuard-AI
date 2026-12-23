"""Persist isolated canary rollout attempts, serving identities and outcome feedback."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from src.api.schemas import FeedbackRequest, PredictionRequest
from src.monitoring.feedback import FeedbackConflict, PredictionNotFound, utc_timestamp


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def predictor_digest(payload: PredictionRequest) -> str:
    readings = payload.model_dump()
    return digest({key: 0.0 if isinstance(value, float) and value == 0 else value for key, value in readings.items()})


def event_record(row: sqlite3.Row) -> dict:
    result = dict(row)
    result["prediction"] = json.loads(result["prediction"]) if result["prediction"] else None
    return result


def rollout_record(row: sqlite3.Row) -> dict:
    result = dict(row)
    result["configuration"] = json.loads(result["configuration"])
    if digest(result["configuration"]) != result["configuration_sha256"]:
        raise ValueError("The recorded rollout configuration checksum is invalid.")
    return result


class CanaryFeedbackStore:
    def __init__(self, path: Path):
        self.path = path

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS rollouts (
                    rollout_id TEXT PRIMARY KEY, started_at TEXT NOT NULL,
                    source TEXT NOT NULL CHECK (source IN ('demo', 'observed')),
                    configuration TEXT NOT NULL, configuration_sha256 TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY, rollout_id TEXT NOT NULL REFERENCES rollouts(rollout_id),
                    request_id TEXT NOT NULL, predictor_sha256 TEXT NOT NULL,
                    assigned_route TEXT NOT NULL CHECK (assigned_route IN ('champion', 'challenger')),
                    started_at TEXT NOT NULL, completed_at TEXT,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'completed', 'failed')),
                    prediction TEXT, error TEXT, latency_ms REAL CHECK (latency_ms >= 0),
                    actual_failure INTEGER CHECK (actual_failure IN (0, 1)),
                    feedback_source TEXT CHECK (feedback_source IN ('demo', 'observed')), feedback_at TEXT,
                    CHECK ((status = 'pending' AND prediction IS NULL AND error IS NULL AND completed_at IS NULL AND latency_ms IS NULL)
                        OR (status = 'completed' AND prediction IS NOT NULL AND error IS NULL AND completed_at IS NOT NULL AND latency_ms IS NOT NULL)
                        OR (status = 'failed' AND prediction IS NULL AND error IS NOT NULL AND completed_at IS NOT NULL AND latency_ms IS NOT NULL)),
                    CHECK ((actual_failure IS NULL AND feedback_source IS NULL AND feedback_at IS NULL)
                        OR (status = 'completed' AND actual_failure IS NOT NULL AND feedback_source IS NOT NULL AND feedback_at IS NOT NULL))
                )
            """)
            connection.execute("CREATE INDEX IF NOT EXISTS canary_events_rollout ON events(rollout_id, started_at, event_id)")

    def open_rollout(self, configuration: dict) -> str:
        rollout_id = uuid4().hex
        with closing(self.connect()) as connection, connection:
            connection.execute("INSERT INTO rollouts VALUES (?, ?, ?, ?, ?)",
                               (rollout_id, utc_timestamp(), configuration["challenger"]["model_source"],
                                canonical_json(configuration), digest(configuration)))
        return rollout_id

    def begin(self, rollout_id: str, request_id: str, assigned: str, payload: PredictionRequest) -> str:
        event_id = uuid4().hex
        with closing(self.connect()) as connection, connection:
            connection.execute("""
                INSERT INTO events (event_id, rollout_id, request_id, predictor_sha256, assigned_route, started_at, status)
                VALUES (?, ?, ?, ?, ?, ?, 'pending')
            """, (event_id, rollout_id, request_id, predictor_digest(payload), assigned, utc_timestamp()))
        return event_id

    def finish(self, event_id: str, latency_ms: float, *, prediction: dict | None = None, error: str | None = None) -> None:
        if (prediction is None) == (error is None):
            raise ValueError("Record either a served prediction or a failed attempt.")
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
            if row is None or row["status"] != "pending":
                raise ValueError("The canary event is missing or has already completed.")
            if prediction is not None and any(prediction.get(key) != value for key, value in (
                ("canary_event_id", event_id), ("rollout_id", row["rollout_id"]),
                ("request_id", row["request_id"]), ("assigned_route", row["assigned_route"])
            )):
                raise ValueError("Prediction identity differs from the recorded canary assignment.")
            connection.execute("""
                UPDATE events SET status=?, completed_at=?, prediction=?, error=?, latency_ms=? WHERE event_id=?
            """, ("completed" if prediction is not None else "failed", utc_timestamp(),
                  canonical_json(prediction) if prediction is not None else None, error, latency_ms, event_id))

    def label(self, event_id: str, feedback: FeedbackRequest) -> dict:
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM events WHERE event_id=?", (event_id,)).fetchone()
            if row is None:
                raise PredictionNotFound("Canary event ID was not found.")
            source = connection.execute("SELECT source FROM rollouts WHERE rollout_id=?", (row["rollout_id"],)).fetchone()[0]
            if row["status"] != "completed" or source != feedback.feedback_source:
                raise FeedbackConflict("Feedback requires a completed prediction and the rollout's original source.")
            if row["actual_failure"] is not None:
                if (row["actual_failure"], row["feedback_source"]) != (feedback.actual_failure, feedback.feedback_source):
                    raise FeedbackConflict("A different outcome has already been recorded for this canary event.")
                return event_record(row)
            connection.execute("UPDATE events SET actual_failure=?, feedback_source=?, feedback_at=? WHERE event_id=?",
                               (feedback.actual_failure, feedback.feedback_source, utc_timestamp(), event_id))
            return event_record(connection.execute("SELECT * FROM events WHERE event_id=?", (event_id,)).fetchone())

    def rollouts(self, limit: int, offset: int) -> dict:
        with closing(self.connect()) as connection:
            connection.execute("BEGIN")
            total = connection.execute("SELECT COUNT(*) FROM rollouts").fetchone()[0]
            rows = connection.execute("SELECT * FROM rollouts ORDER BY started_at DESC, rollout_id DESC LIMIT ? OFFSET ?",
                                      (limit, offset)).fetchall()
            return {"total": total, "items": [rollout_record(row) for row in rows]}

    def history(self, rollout_id: str, limit: int, offset: int) -> dict:
        with closing(self.connect()) as connection:
            connection.execute("BEGIN")
            rollout = connection.execute("SELECT * FROM rollouts WHERE rollout_id=?", (rollout_id,)).fetchone()
            if rollout is None:
                raise PredictionNotFound("Canary rollout ID was not found.")
            total = connection.execute("SELECT COUNT(*) FROM events WHERE rollout_id=?", (rollout_id,)).fetchone()[0]
            rows = connection.execute("SELECT * FROM events WHERE rollout_id=? ORDER BY started_at DESC, event_id DESC LIMIT ? OFFSET ?",
                                      (rollout_id, limit, offset)).fetchall()
            return {"rollout": rollout_record(rollout), "total": total, "items": [event_record(row) for row in rows]}

    def snapshot(self, rollout_id: str) -> tuple[dict, list[dict]]:
        """Read labels and attempts from one consistent database transaction."""
        with closing(self.connect()) as connection:
            connection.execute("BEGIN")
            rollout = connection.execute("SELECT * FROM rollouts WHERE rollout_id=?", (rollout_id,)).fetchone()
            if rollout is None:
                raise PredictionNotFound("Canary rollout ID was not found.")
            rows = connection.execute("SELECT * FROM events WHERE rollout_id=? ORDER BY started_at, event_id", (rollout_id,)).fetchall()
            return rollout_record(rollout), [event_record(row) for row in rows]
