"""Database module for Smart CSV Analyzer.

Provides SQLite persistence for tracking analysis sessions, dataset structural profiles,
data cleaning operations, and machine learning models trained.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path("data/history.db")


def get_connection(db_path: Optional[str | Path] = None) -> sqlite3.Connection:
    """Obtain a SQLite database connection, ensuring directory existence."""
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str | Path] = None) -> None:
    """Initialize SQLite database tables if not already present."""
    conn = get_connection(db_path)
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                total_rows INTEGER NOT NULL,
                total_columns INTEGER NOT NULL,
                cleaning_operations TEXT,
                analysis_summary TEXT,
                model_trained TEXT
            );
            """
        )
    conn.close()


def save_session(
    filename: str,
    total_rows: int,
    total_columns: int,
    cleaning_operations: Optional[List[str]] = None,
    analysis_summary: Optional[str] = None,
    model_trained: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> int:
    """Save an analysis session record into SQLite.

    Args:
        filename: Dataset filename.
        total_rows: Row count.
        total_columns: Column count.
        cleaning_operations: List of transformation logs.
        analysis_summary: Brief textual summary of the dataset.
        model_trained: Description or metric of model trained.
        db_path: Optional database file path.

    Returns:
        Row ID of inserted session record.
    """
    init_db(db_path)
    conn = get_connection(db_path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cleaning_json = json.dumps(cleaning_operations or [])

    with conn:
        cursor = conn.execute(
            """
            INSERT INTO analysis_sessions (
                filename, timestamp, total_rows, total_columns,
                cleaning_operations, analysis_summary, model_trained
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                filename,
                now_str,
                total_rows,
                total_columns,
                cleaning_json,
                analysis_summary or "Dataset loaded and inspected.",
                model_trained or "None",
            ),
        )
        row_id = cursor.lastrowid

    conn.close()
    return int(row_id) if row_id else 0


def get_all_sessions(
    limit: int = 50, db_path: Optional[str | Path] = None
) -> List[Dict[str, Any]]:
    """Retrieve all historical analysis sessions sorted by newest first.

    Args:
        limit: Maximum number of records to return.
        db_path: Optional database file path.

    Returns:
        List of dictionaries representing analysis sessions.
    """
    init_db(db_path)
    conn = get_connection(db_path)
    cursor = conn.execute(
        """
        SELECT id, filename, timestamp, total_rows, total_columns,
               cleaning_operations, analysis_summary, model_trained
        FROM analysis_sessions
        ORDER BY id DESC
        LIMIT ?;
        """,
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()

    sessions = []
    for r in rows:
        try:
            ops = json.loads(r["cleaning_operations"])
        except Exception:
            ops = []
        sessions.append(
            {
                "id": r["id"],
                "filename": r["filename"],
                "timestamp": r["timestamp"],
                "total_rows": r["total_rows"],
                "total_columns": r["total_columns"],
                "cleaning_operations": ops,
                "cleaning_count": len(ops),
                "analysis_summary": r["analysis_summary"],
                "model_trained": r["model_trained"],
            }
        )
    return sessions


def get_session_by_id(
    session_id: int, db_path: Optional[str | Path] = None
) -> Optional[Dict[str, Any]]:
    """Retrieve a single session by its unique ID."""
    init_db(db_path)
    conn = get_connection(db_path)
    cursor = conn.execute(
        """
        SELECT id, filename, timestamp, total_rows, total_columns,
               cleaning_operations, analysis_summary, model_trained
        FROM analysis_sessions
        WHERE id = ?;
        """,
        (session_id,),
    )
    row = cursor.fetchone()
    conn.close()

    if not row:
        return None

    try:
        ops = json.loads(row["cleaning_operations"])
    except Exception:
        ops = []

    return {
        "id": row["id"],
        "filename": row["filename"],
        "timestamp": row["timestamp"],
        "total_rows": row["total_rows"],
        "total_columns": row["total_columns"],
        "cleaning_operations": ops,
        "cleaning_count": len(ops),
        "analysis_summary": row["analysis_summary"],
        "model_trained": row["model_trained"],
    }


def delete_session(session_id: int, db_path: Optional[str | Path] = None) -> bool:
    """Delete a single session record by ID."""
    init_db(db_path)
    conn = get_connection(db_path)
    with conn:
        cursor = conn.execute("DELETE FROM analysis_sessions WHERE id = ?;", (session_id,))
        deleted = cursor.rowcount > 0
    conn.close()
    return deleted


def clear_all_sessions(db_path: Optional[str | Path] = None) -> bool:
    """Clear all records from the analysis_sessions table."""
    init_db(db_path)
    conn = get_connection(db_path)
    with conn:
        conn.execute("DELETE FROM analysis_sessions;")
    conn.close()
    return True
