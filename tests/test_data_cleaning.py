"""Unit tests for the data cleaning module."""

import numpy as np
import pandas as pd
import pytest

from modules.data_cleaning import (
    cast_column_type,
    drop_columns,
    drop_missing_rows,
    impute_categorical,
    impute_numerical,
    remove_duplicates,
    remove_outliers_iqr,
    rename_column,
)


@pytest.fixture
def cleaning_sample_df():
    """Create a sample dataset with missing values, duplicates, and outliers."""
    return pd.DataFrame(
        {
            "id": [1, 2, 2, 4, 5, 6],
            "age": [25.0, 30.0, 30.0, np.nan, 40.0, 150.0],  # 150 is outlier, NaN present
            "category": ["A", "B", "B", "A", np.nan, "A"],
            "score": ["10", "20", "20", "40", "50", "60"],
        }
    )


def test_remove_duplicates(cleaning_sample_df):
    """Verify deduplication removes duplicate records."""
    cleaned, summary, count = remove_duplicates(cleaning_sample_df)
    assert count == 1
    assert len(cleaned) == 5
    assert "Removed 1 duplicate" in summary


def test_drop_missing_rows(cleaning_sample_df):
    """Verify dropping rows containing missing values."""
    cleaned, summary, dropped = drop_missing_rows(cleaning_sample_df, how="any")
    assert dropped == 2  # rows with NaN in age or category
    assert len(cleaned) == 4
    assert cleaned["age"].isna().sum() == 0
    assert cleaned["category"].isna().sum() == 0


def test_impute_numerical_mean(cleaning_sample_df):
    """Verify numerical mean imputation."""
    cleaned, summary = impute_numerical(cleaning_sample_df, "age", strategy="mean")
    assert cleaned["age"].isna().sum() == 0
    assert "using mean" in summary


def test_impute_numerical_median(cleaning_sample_df):
    """Verify numerical median imputation."""
    cleaned, summary = impute_numerical(cleaning_sample_df, "age", strategy="median")
    assert cleaned["age"].isna().sum() == 0
    assert "using median" in summary


def test_impute_numerical_custom(cleaning_sample_df):
    """Verify numerical custom value imputation."""
    cleaned, summary = impute_numerical(cleaning_sample_df, "age", strategy="custom", custom_value=99.0)
    assert cleaned["age"].isna().sum() == 0
    assert (cleaned["age"] == 99.0).sum() == 1


def test_impute_categorical_mode(cleaning_sample_df):
    """Verify categorical mode imputation."""
    cleaned, summary = impute_categorical(cleaning_sample_df, "category", strategy="mode")
    assert cleaned["category"].isna().sum() == 0
    assert "using mode" in summary


def test_impute_categorical_custom(cleaning_sample_df):
    """Verify categorical custom string imputation."""
    cleaned, summary = impute_categorical(cleaning_sample_df, "category", strategy="custom", custom_value="Unknown")
    assert cleaned["category"].isna().sum() == 0
    assert (cleaned["category"] == "Unknown").sum() == 1


def test_remove_outliers_iqr(cleaning_sample_df):
    """Verify outlier removal using IQR."""
    cleaned, summary, removed = remove_outliers_iqr(cleaning_sample_df, "age", factor=1.5)
    assert removed == 1
    assert 150.0 not in cleaned["age"].values


def test_rename_column(cleaning_sample_df):
    """Verify column renaming."""
    cleaned, summary = rename_column(cleaning_sample_df, "category", "dept_group")
    assert "dept_group" in cleaned.columns
    assert "category" not in cleaned.columns

    with pytest.raises(ValueError):
        rename_column(cleaning_sample_df, "nonexistent", "new_col")


def test_cast_column_type(cleaning_sample_df):
    """Verify data type casting."""
    cleaned, summary = cast_column_type(cleaning_sample_df, "score", "integer")
    assert pd.api.types.is_integer_dtype(cleaned["score"])

    cleaned_cat, _ = cast_column_type(cleaning_sample_df, "category", "category")
    assert isinstance(cleaned_cat["category"].dtype, pd.CategoricalDtype)


def test_drop_columns(cleaning_sample_df):
    """Verify dropping columns."""
    cleaned, summary = drop_columns(cleaning_sample_df, ["id", "score"])
    assert "id" not in cleaned.columns
    assert "score" not in cleaned.columns
    assert len(cleaned.columns) == 2

    with pytest.raises(ValueError, match="Cannot drop all columns"):
        drop_columns(cleaning_sample_df, list(cleaning_sample_df.columns))
