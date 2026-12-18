"""Unit tests for the data_loader module."""

import io
import pandas as pd
import pytest

from modules.data_loader import format_bytes, get_dataset_metadata, load_csv


def test_format_bytes():
    """Verify human-readable byte formatting."""
    assert format_bytes(500) == "500.00 B"
    assert "KB" in format_bytes(2048)
    assert "MB" in format_bytes(5 * 1024 * 1024)
    assert format_bytes(-10) == "0 B"


def test_load_csv_valid_buffer():
    """Verify loading from a valid in-memory CSV buffer."""
    csv_text = "id,name,score\n1,Alpha,95.5\n2,Beta,88.0\n3,Gamma,91.2"
    buffer = io.StringIO(csv_text)
    df, metadata = load_csv(buffer)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert list(df.columns) == ["id", "name", "score"]
    assert metadata["total_rows"] == 3
    assert metadata["total_columns"] == 3
    assert "score" in metadata["numerical_columns"]
    assert "name" in metadata["categorical_columns"]


def test_load_csv_custom_delimiter():
    """Verify loading CSV with custom semicolon separator."""
    csv_text = "colA;colB;colC\n10;cat;true\n20;dog;false"
    buffer = io.StringIO(csv_text)
    df, metadata = load_csv(buffer, delimiter=";")

    assert len(df) == 2
    assert metadata["total_columns"] == 3
    assert "colA" in df.columns


def test_load_csv_empty_file():
    """Verify that an empty file raises a ValueError."""
    buffer = io.StringIO("")
    with pytest.raises(ValueError, match="empty"):
        load_csv(buffer)


def test_get_dataset_metadata():
    """Verify detailed metadata calculation."""
    df = pd.DataFrame(
        {
            "num1": [1, 2, None, 4],
            "cat1": ["a", "b", "a", None],
            "num2": [10.5, 20.0, 30.5, 40.0],
        }
    )
    metadata = get_dataset_metadata(df)

    assert metadata["total_rows"] == 4
    assert metadata["total_columns"] == 3
    assert metadata["missing_cells"] == 2
    assert "num1" in metadata["numerical_columns"]
    assert "num2" in metadata["numerical_columns"]
    assert "cat1" in metadata["categorical_columns"]
    assert len(metadata["columns_overview"]) == 3
