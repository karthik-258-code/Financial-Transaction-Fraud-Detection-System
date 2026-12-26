"""SQLite storage for predictions."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

COLUMNS = [
    "transaction_id",
    "transaction_type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "predicted",
    "probability",
    "predicted_at",
]


class PredictionDB:
    """Stores each transaction checked with ``predict`` and the model's answer."""

    def __init__(self, db_path: str = "db/transactions.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transaction_id TEXT,
                    transaction_type TEXT NOT NULL,
                    amount REAL NOT NULL,
                    oldbalanceOrg REAL NOT NULL,
                    newbalanceOrig REAL NOT NULL,
                    oldbalanceDest REAL NOT NULL,
                    newbalanceDest REAL NOT NULL,
                    predicted INTEGER NOT NULL,
                    probability REAL NOT NULL,
                    predicted_at TEXT NOT NULL
                )"""
            )

    def insert(self, record: dict[str, Any]) -> None:
        row = {**record, "predicted_at": datetime.now(timezone.utc).isoformat()}
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                f"INSERT INTO predictions ({', '.join(COLUMNS)}) VALUES ({', '.join('?' for _ in COLUMNS)})",
                [row[column] for column in COLUMNS],
            )

    def counts(self) -> tuple[int, int]:
        """Return how many predictions are stored and how many were fraud."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            return conn.execute("SELECT COUNT(*), COALESCE(SUM(predicted), 0) FROM predictions").fetchone()

    def recent(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return the latest predictions, newest first."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(
                f"SELECT {', '.join(COLUMNS)} FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(zip(COLUMNS, row)) for row in rows]
