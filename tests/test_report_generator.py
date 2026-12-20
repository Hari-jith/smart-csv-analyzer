"""Unit tests for the automated report generator module."""

import pandas as pd
import pytest

from modules.data_loader import get_dataset_metadata
from modules.report_generator import dataframe_to_html_table, generate_html_report


@pytest.fixture
def report_sample_df():
    """Create a sample dataset for report generator tests."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "score": [80.5, 92.0, 75.0, 88.5, 95.0],
            "category": ["A", "B", "A", "B", "C"],
        }
    )


def test_dataframe_to_html_table(report_sample_df):
    """Verify HTML table rendering for normal and empty DataFrames."""
    html_table = dataframe_to_html_table(report_sample_df)
    assert "<table" in html_table
    assert "styled-table" in html_table

    empty_table = dataframe_to_html_table(pd.DataFrame())
    assert "No data available" in empty_table


def test_generate_html_report_basic(report_sample_df):
    """Verify basic HTML report generation."""
    metadata = get_dataset_metadata(report_sample_df)
    report_html = generate_html_report(
        df=report_sample_df,
        filename="test_scores.csv",
        metadata=metadata,
    )

    assert isinstance(report_html, str)
    assert "<!DOCTYPE html>" in report_html
    assert "test_scores.csv" in report_html
    assert "Dataset Preview" in report_html
    assert "Data Quality &amp; Missing Value Diagnostics" in report_html or "Missing Value Diagnostics" in report_html
    assert "Statistical Summary" in report_html
    assert "Outlier Detection" in report_html
    assert "Correlation Insights" in report_html


def test_generate_html_report_with_ml_and_cleaning(report_sample_df):
    """Verify HTML report includes cleaning audit log and ML model summary when provided."""
    metadata = get_dataset_metadata(report_sample_df)
    cleaning_history = [
        "[10:00:00] Removed 2 duplicate rows.",
        "[10:01:00] Imputed missing values in 'score' using mean.",
    ]
    ml_results = {
        "model_name": "Random Forest Regressor",
        "problem_type": "regression",
        "target_column": "score",
        "train_samples": 4,
        "test_samples": 1,
        "metrics": {"R2_Score": 0.88, "RMSE": 2.5, "MAE": 2.1, "MSE": 6.25},
    }

    report_html = generate_html_report(
        df=report_sample_df,
        filename="test_scores.csv",
        metadata=metadata,
        cleaning_history=cleaning_history,
        ml_results=ml_results,
        custom_title="Custom Executive Audit",
    )

    assert "Custom Executive Audit" in report_html
    assert "Machine Learning Model Summary" in report_html
    assert "Random Forest Regressor" in report_html
    assert "Removed 2 duplicate rows" in report_html
    assert "Imputed missing values" in report_html
