"""Unit tests for the EDA module."""

import numpy as np
import pandas as pd
import pytest

from modules.eda import (
    detect_duplicates,
    detect_outliers_iqr,
    get_correlation_matrix,
    get_missing_values_summary,
    get_statistical_summary,
    get_unique_counts,
    plot_categorical_frequency,
    plot_correlation_heatmap,
    plot_missing_values,
    plot_numerical_distribution,
)


@pytest.fixture
def sample_test_df():
    """Create a controlled DataFrame for EDA testing."""
    return pd.DataFrame(
        {
            "age": [20, 25, 30, 35, 100],  # 100 is an outlier
            "salary": [40000, 50000, 60000, 70000, 80000],
            "department": ["Sales", "Engineering", "Sales", "HR", "Sales"],
            "rating": [3.5, np.nan, 4.0, 4.5, 5.0],
        }
    )


def test_get_statistical_summary(sample_test_df):
    """Verify statistical summary generation for numeric and categorical features."""
    summary = get_statistical_summary(sample_test_df)
    assert "numerical" in summary
    assert "categorical" in summary

    num_summary = summary["numerical"]
    assert "age" in num_summary.index
    assert "salary" in num_summary.index
    assert "median" in num_summary.columns
    assert "skewness" in num_summary.columns

    cat_summary = summary["categorical"]
    assert "department" in cat_summary.index


def test_get_missing_values_summary(sample_test_df):
    """Verify missing values table and percentage calculation."""
    missing_df = get_missing_values_summary(sample_test_df)
    assert "rating" in missing_df["Column"].values

    rating_row = missing_df[missing_df["Column"] == "rating"].iloc[0]
    assert rating_row["Missing Count"] == 1
    assert rating_row["Missing (%)"] == 20.0


def test_detect_duplicates():
    """Verify duplicate row detection."""
    df_with_dups = pd.DataFrame(
        {
            "col1": [1, 2, 2, 3],
            "col2": ["a", "b", "b", "c"],
        }
    )
    dup_count, dup_pct, dup_df = detect_duplicates(df_with_dups)
    assert dup_count == 1
    assert dup_pct == 25.0
    assert len(dup_df) == 2  # both duplicate rows in mask


def test_get_unique_counts(sample_test_df):
    """Verify unique values calculation."""
    unique_df = get_unique_counts(sample_test_df)
    assert len(unique_df) == 4
    dept_row = unique_df[unique_df["Column"] == "department"].iloc[0]
    assert dept_row["Unique Values"] == 3


def test_detect_outliers_iqr(sample_test_df):
    """Verify IQR outlier detection."""
    summary_df, outlier_records = detect_outliers_iqr(sample_test_df, factor=1.5)
    assert not summary_df.empty

    age_row = summary_df[summary_df["Column"] == "age"].iloc[0]
    assert age_row["Outlier Count"] == 1
    assert "age" in outlier_records
    assert outlier_records["age"].iloc[0]["age"] == 100


def test_get_correlation_matrix(sample_test_df):
    """Verify correlation matrix and feature pair ranking."""
    corr, pairs = get_correlation_matrix(sample_test_df, method="pearson")
    assert not corr.empty
    assert corr.shape == (3, 3)  # age, salary, rating
    assert not pairs.empty
    assert "Feature 1" in pairs.columns


def test_plotly_chart_generation(sample_test_df):
    """Verify chart helper generation produces valid figures without error."""
    missing_df = get_missing_values_summary(sample_test_df)
    fig_missing = plot_missing_values(missing_df)
    assert fig_missing is not None

    corr, _ = get_correlation_matrix(sample_test_df)
    fig_corr = plot_correlation_heatmap(corr)
    assert fig_corr is not None

    fig_num = plot_numerical_distribution(sample_test_df, "salary")
    assert fig_num is not None

    fig_cat = plot_categorical_frequency(sample_test_df, "department")
    assert fig_cat is not None
