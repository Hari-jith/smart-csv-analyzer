"""Data Cleaning Module for Smart CSV Analyzer.

Provides deterministic data cleaning operations: duplicate removal,
missing value handling (imputation and dropping), IQR outlier removal,
column renaming, type casting, and column deletion.
"""

from __future__ import annotations

from typing import List, Tuple, Union
import numpy as np
import pandas as pd


def remove_duplicates(
    df: pd.DataFrame, subset: List[str] | None = None, keep: str = "first"
) -> Tuple[pd.DataFrame, str, int]:
    """Remove duplicate rows from a DataFrame.

    Args:
        df: Input DataFrame.
        subset: Columns to consider for identifying duplicates (None for all).
        keep: 'first', 'last', or False.

    Returns:
        Tuple of (cleaned_df, operation_summary, removed_count).
    """
    initial_rows = len(df)
    cleaned = df.drop_duplicates(subset=subset, keep=keep).copy()
    removed_count = initial_rows - len(cleaned)

    scope_str = f"columns {subset}" if subset else "all columns"
    summary = f"Removed {removed_count} duplicate row(s) considering {scope_str}."
    return cleaned, summary, removed_count


def drop_missing_rows(
    df: pd.DataFrame, how: str = "any", subset: List[str] | None = None
) -> Tuple[pd.DataFrame, str, int]:
    """Drop rows containing missing values.

    Args:
        df: Input DataFrame.
        how: 'any' (drop if any NaN) or 'all' (drop if all NaN).
        subset: Specific columns to evaluate.

    Returns:
        Tuple of (cleaned_df, operation_summary, dropped_count).
    """
    initial_rows = len(df)
    cleaned = df.dropna(how=how, subset=subset).copy()
    dropped_count = initial_rows - len(cleaned)

    scope_str = f"in columns {subset}" if subset else "across all columns"
    summary = f"Dropped {dropped_count} row(s) with missing values ({how}) {scope_str}."
    return cleaned, summary, dropped_count


def impute_numerical(
    df: pd.DataFrame,
    column: str,
    strategy: str = "mean",
    custom_value: float | None = None,
) -> Tuple[pd.DataFrame, str]:
    """Impute missing numerical values using mean, median, or a custom number.

    Args:
        df: Input DataFrame.
        column: Numerical column to impute.
        strategy: 'mean', 'median', or 'custom'.
        custom_value: Number to use when strategy is 'custom'.

    Returns:
        Tuple of (cleaned_df, operation_summary).

    Raises:
        ValueError: If column not in DataFrame or column is not numeric.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in dataset.")
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Column '{column}' is not numeric.")

    cleaned = df.copy()
    nan_count = int(cleaned[column].isna().sum())

    if nan_count == 0:
        return cleaned, f"No missing values found in column '{column}'."

    if strategy == "mean":
        fill_val = cleaned[column].mean()
        cleaned[column] = cleaned[column].fillna(fill_val)
        summary = f"Imputed {nan_count} missing value(s) in '{column}' using mean ({fill_val:.3f})."
    elif strategy == "median":
        fill_val = cleaned[column].median()
        cleaned[column] = cleaned[column].fillna(fill_val)
        summary = f"Imputed {nan_count} missing value(s) in '{column}' using median ({fill_val:.3f})."
    elif strategy == "custom":
        if custom_value is None:
            raise ValueError("Custom value must be provided for custom strategy.")
        cleaned[column] = cleaned[column].fillna(custom_value)
        summary = f"Imputed {nan_count} missing value(s) in '{column}' with custom value ({custom_value})."
    else:
        raise ValueError(f"Unknown numerical imputation strategy: '{strategy}'")

    return cleaned, summary


def impute_categorical(
    df: pd.DataFrame,
    column: str,
    strategy: str = "mode",
    custom_value: str | None = None,
) -> Tuple[pd.DataFrame, str]:
    """Impute missing categorical values using mode or a custom string.

    Args:
        df: Input DataFrame.
        column: Categorical/text column to impute.
        strategy: 'mode' or 'custom'.
        custom_value: String to use when strategy is 'custom'.

    Returns:
        Tuple of (cleaned_df, operation_summary).

    Raises:
        ValueError: If column is not found in DataFrame.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in dataset.")

    cleaned = df.copy()
    nan_count = int(cleaned[column].isna().sum())

    if nan_count == 0:
        return cleaned, f"No missing values found in column '{column}'."

    if strategy == "mode":
        mode_series = cleaned[column].mode(dropna=True)
        if mode_series.empty:
            raise ValueError(f"Cannot calculate mode for empty/all-null column '{column}'.")
        mode_val = mode_series.iloc[0]
        cleaned[column] = cleaned[column].fillna(mode_val)
        summary = f"Imputed {nan_count} missing value(s) in '{column}' using mode ('{mode_val}')."
    elif strategy == "custom":
        if custom_value is None:
            raise ValueError("Custom replacement string must be provided.")
        cleaned[column] = cleaned[column].fillna(custom_value)
        summary = f"Imputed {nan_count} missing value(s) in '{column}' with custom value ('{custom_value}')."
    else:
        raise ValueError(f"Unknown categorical imputation strategy: '{strategy}'")

    return cleaned, summary


def remove_outliers_iqr(
    df: pd.DataFrame, column: str, factor: float = 1.5
) -> Tuple[pd.DataFrame, str, int]:
    """Detect and remove rows containing outliers in a specified numerical column using IQR.

    Args:
        df: Input DataFrame.
        column: Numerical column to prune outliers from.
        factor: Multiplier for IQR threshold (default 1.5).

    Returns:
        Tuple of (cleaned_df, operation_summary, removed_count).

    Raises:
        ValueError: If column not in DataFrame or column is not numeric.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in dataset.")
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Column '{column}' is not numeric.")

    series = df[column].dropna()
    if series.empty:
        return df.copy(), f"Column '{column}' has no valid values.", 0

    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - (factor * iqr)
    upper_bound = q3 + (factor * iqr)

    outlier_mask = (df[column] < lower_bound) | (df[column] > upper_bound)
    removed_count = int(outlier_mask.sum())
    cleaned = df[~outlier_mask].copy()

    summary = (
        f"Removed {removed_count} outlier row(s) from '{column}' "
        f"[bounds: {lower_bound:.2f} to {upper_bound:.2f}, factor: {factor}]."
    )
    return cleaned, summary, removed_count


def rename_column(df: pd.DataFrame, old_name: str, new_name: str) -> Tuple[pd.DataFrame, str]:
    """Rename a single column.

    Args:
        df: Input DataFrame.
        old_name: Existing column name.
        new_name: New column name.

    Returns:
        Tuple of (cleaned_df, operation_summary).

    Raises:
        ValueError: If old_name not present or new_name already exists.
    """
    if old_name not in df.columns:
        raise ValueError(f"Column '{old_name}' does not exist.")
    new_name_clean = new_name.strip()
    if not new_name_clean:
        raise ValueError("New column name cannot be empty.")
    if new_name_clean in df.columns and new_name_clean != old_name:
        raise ValueError(f"A column named '{new_name_clean}' already exists.")

    cleaned = df.rename(columns={old_name: new_name_clean})
    summary = f"Renamed column '{old_name}' to '{new_name_clean}'."
    return cleaned, summary


def cast_column_type(
    df: pd.DataFrame, column: str, target_type: str
) -> Tuple[pd.DataFrame, str]:
    """Convert a column to a new data type.

    Supported types: 'integer', 'float', 'string', 'category', 'datetime', 'boolean'.

    Args:
        df: Input DataFrame.
        column: Column name to convert.
        target_type: Target data type string.

    Returns:
        Tuple of (cleaned_df, operation_summary).

    Raises:
        ValueError: If column not found or conversion fails.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    cleaned = df.copy()
    old_dtype = str(cleaned[column].dtype)

    try:
        if target_type == "integer":
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce").astype("Int64")
        elif target_type == "float":
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce").astype(float)
        elif target_type == "string":
            cleaned[column] = cleaned[column].astype(str)
        elif target_type == "category":
            cleaned[column] = cleaned[column].astype("category")
        elif target_type == "datetime":
            cleaned[column] = pd.to_datetime(cleaned[column], errors="coerce")
        elif target_type == "boolean":
            cleaned[column] = cleaned[column].astype(bool)
        else:
            raise ValueError(f"Unsupported target data type: '{target_type}'")
    except Exception as err:
        raise ValueError(f"Failed to cast '{column}' from {old_dtype} to {target_type}: {err}")

    new_dtype = str(cleaned[column].dtype)
    summary = f"Converted '{column}' data type from '{old_dtype}' to '{new_dtype}'."
    return cleaned, summary


def drop_columns(df: pd.DataFrame, columns_to_drop: List[str]) -> Tuple[pd.DataFrame, str]:
    """Drop specified columns from DataFrame.

    Args:
        df: Input DataFrame.
        columns_to_drop: List of column names to remove.

    Returns:
        Tuple of (cleaned_df, operation_summary).

    Raises:
        ValueError: If any column is not in DataFrame or if attempting to drop all columns.
    """
    if not columns_to_drop:
        return df.copy(), "No columns selected to drop."

    missing_cols = [c for c in columns_to_drop if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Columns not found: {missing_cols}")

    if len(columns_to_drop) >= len(df.columns):
        raise ValueError("Cannot drop all columns in the dataset.")

    cleaned = df.drop(columns=columns_to_drop).copy()
    summary = f"Dropped column(s): {columns_to_drop}."
    return cleaned, summary
