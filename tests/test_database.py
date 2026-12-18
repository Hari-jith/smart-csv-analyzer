"""Unit tests for the database module."""

from pathlib import Path
import pytest

from modules.database import (
    clear_all_sessions,
    delete_session,
    get_all_sessions,
    get_session_by_id,
    init_db,
    save_session,
)


@pytest.fixture
def temp_db(tmp_path: Path):
    """Provide a temporary database path for isolated testing."""
    db_file = tmp_path / "test_history.db"
    init_db(db_file)
    return str(db_file)


def test_init_db(temp_db):
    """Verify database initialization creates schema."""
    assert Path(temp_db).exists()
    sessions = get_all_sessions(db_path=temp_db)
    assert len(sessions) == 0


def test_save_and_get_session(temp_db):
    """Verify saving and retrieving sessions."""
    row_id = save_session(
        filename="sales_data.csv",
        total_rows=1500,
        total_columns=8,
        cleaning_operations=["Dropped 5 null rows", "Renamed colA to Sales"],
        analysis_summary="Quarterly financial metrics",
        model_trained="Linear Regression (R²: 0.91)",
        db_path=temp_db,
    )

    assert row_id > 0

    sessions = get_all_sessions(db_path=temp_db)
    assert len(sessions) == 1
    s = sessions[0]
    assert s["filename"] == "sales_data.csv"
    assert s["total_rows"] == 1500
    assert s["total_columns"] == 8
    assert len(s["cleaning_operations"]) == 2
    assert "Linear Regression" in s["model_trained"]


def test_get_session_by_id(temp_db):
    """Verify retrieving a specific session by primary key ID."""
    id1 = save_session("file1.csv", 100, 5, db_path=temp_db)
    id2 = save_session("file2.csv", 200, 10, db_path=temp_db)

    sess1 = get_session_by_id(id1, db_path=temp_db)
    assert sess1 is not None
    assert sess1["filename"] == "file1.csv"

    sess2 = get_session_by_id(id2, db_path=temp_db)
    assert sess2 is not None
    assert sess2["filename"] == "file2.csv"

    assert get_session_by_id(9999, db_path=temp_db) is None


def test_delete_session(temp_db):
    """Verify deleting a single session record."""
    row_id = save_session("temp.csv", 50, 3, db_path=temp_db)
    assert get_session_by_id(row_id, db_path=temp_db) is not None

    deleted = delete_session(row_id, db_path=temp_db)
    assert deleted is True
    assert get_session_by_id(row_id, db_path=temp_db) is None


def test_clear_all_sessions(temp_db):
    """Verify clearing all records from database."""
    save_session("fileA.csv", 10, 2, db_path=temp_db)
    save_session("fileB.csv", 20, 4, db_path=temp_db)
    assert len(get_all_sessions(db_path=temp_db)) == 2

    cleared = clear_all_sessions(db_path=temp_db)
    assert cleared is True
    assert len(get_all_sessions(db_path=temp_db)) == 0
