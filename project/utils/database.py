"""SQLite database utilities for PhishGuard.

Stores only non-sensitive prediction metadata (prediction label, confidence,
timestamp, email character length, URL risk tier, and model mode).
Full email text and submitted URLs are NEVER stored in the database.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "database" / "phishguard.db"

VALID_PREDICTIONS = {"Phishing", "Legitimate", "Spam"}


class DatabaseError(Exception):
    """Raised when a SQLite database operation fails."""


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with safe commit/rollback and closing."""
    conn: sqlite3.Connection | None = None
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        if conn is not None:
            conn.rollback()
        raise DatabaseError(f"Database operation failed: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the predictions table or automatically migrate older 2-class schemas."""
    create_table_sql = """
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction TEXT NOT NULL CHECK (prediction IN ('Phishing', 'Legitimate', 'Spam')),
        confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 100.0),
        email_length INTEGER NOT NULL DEFAULT 0,
        url_risk TEXT NOT NULL DEFAULT 'Not Provided',
        model_mode TEXT NOT NULL DEFAULT 'DEMO',
        created_at TEXT NOT NULL
    );
    """
    create_index_sql = """
    CREATE INDEX IF NOT EXISTS idx_predictions_created_at
    ON predictions (created_at);
    """
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='predictions';"
        ).fetchone()

        if row is not None and "'Spam'" not in (row["sql"] or ""):
            conn.execute("ALTER TABLE predictions RENAME TO predictions_old;")
            conn.execute(create_table_sql)
            conn.execute(
                """
                INSERT INTO predictions (id, prediction, confidence, email_length, url_risk, model_mode, created_at)
                SELECT id, prediction, confidence, email_length, url_risk, model_mode, created_at
                FROM predictions_old;
                """
            )
            conn.execute("DROP TABLE predictions_old;")
        else:
            conn.execute(create_table_sql)

        conn.execute(create_index_sql)


def save_prediction(
    prediction: str,
    confidence: float,
    email_length: int = 0,
    url_risk: str = "Not Provided",
    model_mode: str = "DEMO",
    db_path: Path = DB_PATH,
) -> int:
    """Persist a single prediction result without storing the email body."""
    if prediction not in VALID_PREDICTIONS:
        raise ValueError(
            f"Invalid prediction '{prediction}'. Expected one of {sorted(VALID_PREDICTIONS)}."
        )

    confidence_val = round(float(confidence), 2)
    if not (0.0 <= confidence_val <= 100.0):
        raise ValueError(f"Confidence must be between 0 and 100, got {confidence_val}.")

    safe_length = max(0, int(email_length))
    safe_url_risk = str(url_risk or "Not Provided")[:32]
    safe_mode = str(model_mode or "DEMO")[:32]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    init_db(db_path)

    insert_sql = """
    INSERT INTO predictions (prediction, confidence, email_length, url_risk, model_mode, created_at)
    VALUES (?, ?, ?, ?, ?, ?);
    """
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            insert_sql,
            (prediction, confidence_val, safe_length, safe_url_risk, safe_mode, timestamp),
        )
        return int(cursor.lastrowid)


def get_summary_stats(db_path: Path = DB_PATH) -> dict:
    """Return aggregate counts and average confidence from the database."""
    init_db(db_path)

    query = """
    SELECT
        COUNT(*) AS total_count,
        COALESCE(SUM(CASE WHEN prediction = 'Phishing' THEN 1 ELSE 0 END), 0) AS phishing_count,
        COALESCE(SUM(CASE WHEN prediction = 'Legitimate' THEN 1 ELSE 0 END), 0) AS legitimate_count,
        COALESCE(SUM(CASE WHEN prediction = 'Spam' THEN 1 ELSE 0 END), 0) AS spam_count,
        COALESCE(AVG(confidence), 0.0) AS avg_confidence
    FROM predictions;
    """
    with get_connection(db_path) as conn:
        row = conn.execute(query).fetchone()

    return {
        "total_count": int(row["total_count"]),
        "phishing_count": int(row["phishing_count"]),
        "legitimate_count": int(row["legitimate_count"]),
        "spam_count": int(row["spam_count"]),
        "avg_confidence": round(float(row["avg_confidence"]), 2),
    }


def get_recent_predictions(limit: int = 25, db_path: Path = DB_PATH) -> list[dict]:
    """Retrieve the most recent prediction records ordered newest first."""
    init_db(db_path)
    safe_limit = max(1, min(int(limit), 500))

    query = """
    SELECT id, prediction, confidence, email_length, url_risk, model_mode, created_at
    FROM predictions
    ORDER BY created_at DESC, id DESC
    LIMIT ?;
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query, (safe_limit,)).fetchall()

    return [dict(row) for row in rows]


def get_all_predictions(db_path: Path = DB_PATH) -> list[dict]:
    """Retrieve all prediction records ordered chronologically."""
    init_db(db_path)

    query = """
    SELECT id, prediction, confidence, email_length, url_risk, model_mode, created_at
    FROM predictions
    ORDER BY created_at ASC, id ASC;
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(query).fetchall()

    return [dict(row) for row in rows]
