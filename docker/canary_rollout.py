"""Durable host-side journal for explicit canary traffic changes."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RolloutJournal:
    def __init__(self, path: Path):
        self.path = path

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=300)
        connection.row_factory = sqlite3.Row
        connection.execute("""CREATE TABLE IF NOT EXISTS changes (
            sequence INTEGER PRIMARY KEY, request_id TEXT UNIQUE NOT NULL, started_at TEXT NOT NULL,
            finished_at TEXT, request TEXT NOT NULL, state TEXT NOT NULL, result TEXT)""")
        return connection

    @staticmethod
    def decode(row: sqlite3.Row) -> dict:
        return {**dict(row), "request": json.loads(row["request"]),
                "result": json.loads(row["result"]) if row["result"] else None}

    def history(self) -> list[dict]:
        if not self.path.is_file():
            return []
        with closing(self.connect()) as connection:
            return [self.decode(row) for row in connection.execute("SELECT * FROM changes ORDER BY sequence DESC LIMIT 100")]

    def latest_applied(self) -> dict | None:
        with closing(self.connect()) as connection:
            row = connection.execute("SELECT * FROM changes WHERE state='applied' ORDER BY sequence DESC LIMIT 1").fetchone()
            return self.decode(row) if row else None

    def begin(self, request_id: str, request: dict) -> dict | None:
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM changes WHERE request_id=?", (request_id,)).fetchone()
            if row:
                existing = self.decode(row)
                if existing["request"] != request:
                    raise ValueError("The request ID is already bound to a different traffic change.")
                if existing["state"] != "applied":
                    raise ValueError("This request is already recorded without a successful change. Inspect the history.")
                return existing["result"]
            if request["action"] != "rollback" and connection.execute(
                "SELECT 1 FROM changes WHERE state='pending' LIMIT 1"
            ).fetchone():
                raise ValueError("An interrupted traffic change requires an explicit Champion rollback first.")
            connection.execute("INSERT INTO changes (request_id, started_at, request, state) VALUES (?, ?, ?, 'pending')",
                               (request_id, now(), json.dumps(request, sort_keys=True)))
        return None

    def finish(self, request_id: str, state: str, result: dict) -> None:
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            changed = connection.execute("UPDATE changes SET state=?, result=?, finished_at=? WHERE request_id=? AND state='pending'",
                                         (state, json.dumps(result, sort_keys=True), now(), request_id))
            if changed.rowcount != 1:
                raise ValueError("The pending rollout action could not be finalized.")
            if state == "applied" and result["action"] == "rollback":
                connection.execute("UPDATE changes SET state='interrupted', result=?, finished_at=? WHERE state='pending'",
                                   (json.dumps({"recovered_by": request_id}), now()))
