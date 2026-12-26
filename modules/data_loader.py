"""Data loader module for Smart CSV Analyzer.

Provides utilities for reading CSV data with robust error handling,
encoding auto-detection, and dataset metadata extraction.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import pandas as pd


def format_bytes(size_bytes: int | float) -> str:
    """Format byte count into a human-readable string.

    Args:
        size_bytes: Size in bytes.

    Returns:
        Formatted string such as '1.20 MB' or '450.00 KB'.
    """
    if size_bytes < 0:
        return "0 B"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(size_bytes) < 1024.0:
            return f"{size_bytes:3.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def load_csv(
    file_source: Union[str, Path, io.BytesIO, io.StringIO, Any],
    delimiter: str | None = None,
    encoding: str | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load a CSV file into a pandas DataFrame with automatic fallbacks.

    Args:
        file_source: File path, Path object, or file-like buffer.
        delimiter: Specific delimiter to use. If None, auto-detected.
        encoding: Specific text encoding. If None, tries utf-8, latin1, cp1252.

    Returns:
        Tuple of (pd.DataFrame, metadata_dictionary).

    Raises:
        ValueError: If file is empty or cannot be parsed as tabular CSV.
        FileNotFoundError: If a string/Path source is not found on disk.
    """
    # Check for empty file/buffer upfront
    if hasattr(file_source, "seek"):
        file_source.seek(0, io.SEEK_END)
        size = file_source.tell()
        file_source.seek(0)
        if size == 0:
            raise ValueError("The provided file is empty.")
    elif isinstance(file_source, (str, Path)):
        p = Path(file_source)
        if p.exists() and p.stat().st_size == 0:
            raise ValueError("The provided file is empty.")

    encodings_to_try = [encoding] if encoding else ["utf-8", "latin1", "cp1252"]
    last_error: Exception | None = None
    df: pd.DataFrame | None = None

    for enc in encodings_to_try:
        try:
            if hasattr(file_source, "seek"):
                file_source.seek(0)

            # Auto-detect separator if delimiter is not explicitly provided
            if delimiter:
                df = pd.read_csv(file_source, sep=delimiter, encoding=enc)
            else:
                # Engine 'python' with sep=None infers delimiters like , ; \t
                df = pd.read_csv(file_source, sep=None, engine="python", encoding=enc)

            if df is not None:
                break
        except (UnicodeDecodeError, UnicodeError) as err:
            last_error = err
            continue
        except pd.errors.EmptyDataError:
            raise ValueError("The provided file is empty.")
        except Exception as err:
            last_error = err
            if "empty" in str(err).lower():
                raise ValueError("The provided file is empty.")
            continue

    if df is None:
        raise ValueError(f"Failed to load CSV file: {last_error}")

    if df.empty:
        raise ValueError("The parsed dataset contains no rows.")

    metadata = get_dataset_metadata(df)
    return df, metadata


def get_dataset_metadata(df: pd.DataFrame) -> Dict[str, Any]:
    """Extract structural and statistical metadata from a DataFrame.

    Args:
        df: Pandas DataFrame to analyze.

    Returns:
        Dictionary containing counts, column types, and memory metrics.
    """
    total_rows, total_cols = df.shape
    memory_bytes = int(df.memory_usage(deep=True).sum())
    memory_formatted = format_bytes(memory_bytes)

    num_cols: List[str] = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols: List[str] = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    dt_cols: List[str] = df.select_dtypes(include=["datetime"]).columns.tolist()
    other_cols: List[str] = [
        c for c in df.columns if c not in num_cols and c not in cat_cols and c not in dt_cols
    ]

    total_cells = total_rows * total_cols
    missing_cells = int(df.isna().sum().sum())
    missing_percentage = (missing_cells / total_cells * 100) if total_cells > 0 else 0.0

    duplicate_rows = int(df.duplicated().sum())
    duplicate_percentage = (duplicate_rows / total_rows * 100) if total_rows > 0 else 0.0

    columns_overview = []
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        null_pct = (null_count / total_rows * 100) if total_rows > 0 else 0.0
        unique_cnt = int(df[col].nunique(dropna=True))

        col_type = "Numerical" if col in num_cols else (
            "Categorical" if col in cat_cols else (
                "Datetime" if col in dt_cols else "Other"
            )
        )

        columns_overview.append(
            {
                "Column Name": col,
                "Data Type": str(df[col].dtype),
                "Classification": col_type,
                "Non-Null Count": total_rows - null_count,
                "Missing Values": null_count,
                "Missing (%)": round(null_pct, 2),
                "Unique Values": unique_cnt,
            }
        )

    return {
        "total_rows": total_rows,
        "total_columns": total_cols,
        "memory_bytes": memory_bytes,
        "memory_formatted": memory_formatted,
        "numerical_columns": num_cols,
        "categorical_columns": cat_cols,
        "datetime_columns": dt_cols,
        "other_columns": other_cols,
        "missing_cells": missing_cells,
        "missing_percentage": round(missing_percentage, 2),
        "duplicate_rows": duplicate_rows,
        "duplicate_percentage": round(duplicate_percentage, 2),
        "columns_overview": pd.DataFrame(columns_overview),
    }
