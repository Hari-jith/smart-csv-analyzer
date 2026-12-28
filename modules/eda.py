"""Exploratory Data Analysis (EDA) module for Smart CSV Analyzer.

Provides functions for statistical profiling, missing data analysis,
duplicate detection, outlier identification using the IQR method,
and interactive Plotly visualization helpers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def get_statistical_summary(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Generate comprehensive statistical summaries for numeric and categorical features.

    Args:
        df: Input DataFrame.

    Returns:
        Dict with keys 'numerical' and 'categorical' containing summary DataFrames.
    """
    num_df = df.select_dtypes(include=[np.number])
    cat_df = df.select_dtypes(include=["object", "category", "string", "bool"])

    num_summary = pd.DataFrame()
    if not num_df.empty:
        # Standard describe plus median, skewness, variance
        desc = num_df.describe().T
        desc["median"] = num_df.median(numeric_only=True)
        desc["variance"] = num_df.var(numeric_only=True)
        desc["skewness"] = num_df.skew(numeric_only=True)
        desc["kurtosis"] = num_df.kurt(numeric_only=True)
        desc["missing_count"] = num_df.isna().sum()
        desc["missing_pct"] = (num_df.isna().sum() / len(df) * 100).round(2)
        num_summary = desc.round(3)

    cat_summary = pd.DataFrame()
    if not cat_df.empty:
        desc_cat = cat_df.describe().T
        desc_cat["missing_count"] = cat_df.isna().sum()
        desc_cat["missing_pct"] = (cat_df.isna().sum() / len(df) * 100).round(2)
        cat_summary = desc_cat

    return {
        "numerical": num_summary,
        "categorical": cat_summary,
    }


def get_missing_values_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute missing value counts and percentages per column.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame detailing missing counts, percentages, and data types.
    """
    null_counts = df.isna().sum()
    null_percentages = (null_counts / len(df) * 100).round(2)
    dtypes = df.dtypes.astype(str)

    summary = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": dtypes,
            "Missing Count": null_counts,
            "Missing (%)": null_percentages,
            "Present Count": len(df) - null_counts,
        }
    ).reset_index(drop=True)

    return summary.sort_values(by="Missing Count", ascending=False)


def detect_duplicates(df: pd.DataFrame) -> Tuple[int, float, pd.DataFrame]:
    """Identify duplicate rows in the dataset.

    Args:
        df: Input DataFrame.

    Returns:
        Tuple of (duplicate_count, duplicate_percentage, duplicate_rows_df).
    """
    dup_mask = df.duplicated(keep=False)
    dup_count = int(df.duplicated(keep="first").sum())
    dup_pct = round((dup_count / len(df) * 100) if len(df) > 0 else 0.0, 2)
    dup_df = df[dup_mask].copy()

    return dup_count, dup_pct, dup_df


def get_unique_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate the number of unique elements and unique ratio per column.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame containing column name, unique count, and cardinality ratio.
    """
    records = []
    total_len = len(df)
    for col in df.columns:
        n_unique = int(df[col].nunique(dropna=True))
        ratio = round((n_unique / total_len * 100) if total_len > 0 else 0.0, 2)
        records.append(
            {
                "Column": col,
                "Unique Values": n_unique,
                "Cardinality Ratio (%)": ratio,
                "Sample Values": str(df[col].dropna().unique()[:3].tolist()),
            }
        )
    return pd.DataFrame(records)


def detect_outliers_iqr(
    df: pd.DataFrame, factor: float = 1.5
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Detect numerical outliers using the Interquartile Range (IQR) method.

    Formula:
        IQR = Q3 - Q1
        Lower Bound = Q1 - factor * IQR
        Upper Bound = Q3 + factor * IQR

    Args:
        df: Input DataFrame.
        factor: Multiplier for IQR (default is 1.5).

    Returns:
        Tuple of (outlier_summary_df, dict_of_outlier_rows_by_column).
    """
    num_df = df.select_dtypes(include=[np.number])
    summary_rows = []
    outlier_records: Dict[str, pd.DataFrame] = {}

    for col in num_df.columns:
        series = num_df[col].dropna()
        if series.empty:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - (factor * iqr)
        upper_bound = q3 + (factor * iqr)

        outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        outlier_count = int(outlier_mask.sum())
        outlier_pct = round((outlier_count / len(df) * 100) if len(df) > 0 else 0.0, 2)

        if outlier_count > 0:
            outlier_records[col] = df[outlier_mask].copy()

        summary_rows.append(
            {
                "Column": col,
                "Q1 (25%)": round(q1, 3),
                "Q3 (75%)": round(q3, 3),
                "IQR": round(iqr, 3),
                "Lower Bound": round(lower_bound, 3),
                "Upper Bound": round(upper_bound, 3),
                "Outlier Count": outlier_count,
                "Outlier (%)": outlier_pct,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(by="Outlier Count", ascending=False)
    return summary_df, outlier_records


def get_correlation_matrix(
    df: pd.DataFrame, method: str = "pearson"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the correlation matrix and strongest feature relationships.

    Args:
        df: Input DataFrame.
        method: Correlation method ('pearson', 'spearman', 'kendall').

    Returns:
        Tuple of (correlation_matrix_df, sorted_pairs_df).
    """
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        empty = pd.DataFrame()
        return empty, empty

    corr = num_df.corr(method=method).round(3)

    # Extract upper triangle pairs to rank highest correlations
    pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            col1 = cols[i]
            col2 = cols[j]
            val = corr.loc[col1, col2]
            if not np.isnan(val):
                pairs.append(
                    {
                        "Feature 1": col1,
                        "Feature 2": col2,
                        "Correlation": val,
                        "Absolute Correlation": abs(val),
                    }
                )

    pairs_df = pd.DataFrame(pairs)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values(by="Absolute Correlation", ascending=False).reset_index(
            drop=True
        )
    return corr, pairs_df


# Plotly Interactive Chart Helpers for EDA


def plot_missing_values(missing_df: pd.DataFrame) -> go.Figure:
    """Create an interactive bar chart of missing values."""
    filtered = missing_df[missing_df["Missing Count"] > 0]
    if filtered.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="🎉 No missing values detected in this dataset!",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16, color="#059669"),
        )
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=20))
        return fig

    fig = px.bar(
        filtered,
        x="Column",
        y="Missing Count",
        color="Missing (%)",
        text="Missing Count",
        labels={"Missing Count": "Number of Missing Entries", "Column": "Feature"},
        title="Missing Values by Feature",
        color_continuous_scale="Reds",
    )
    fig.update_layout(xaxis_tickangle=-45, height=420)
    return fig


def plot_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Create an interactive correlation heatmap using Plotly."""
    if corr_df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="Dataset requires at least 2 numerical features for correlation.",
            showarrow=False,
            font=dict(size=14, color="#6B7280"),
        )
        return fig

    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        title="Interactive Correlation Matrix",
    )
    fig.update_layout(height=520, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plot_numerical_distribution(df: pd.DataFrame, column: str) -> go.Figure:
    """Create a combined histogram and box plot for a numerical column."""
    fig = px.histogram(
        df,
        x=column,
        marginal="box",
        nbins=35,
        title=f"Distribution & Spread: {column}",
        color_discrete_sequence=["#2563EB"],
        opacity=0.85,
    )
    fig.update_layout(bargap=0.08, height=450)
    return fig


def plot_categorical_frequency(df: pd.DataFrame, column: str, top_n: int = 15) -> go.Figure:
    """Create a frequency bar chart for a categorical column."""
    val_counts = df[column].value_counts(dropna=False).head(top_n).reset_index()
    val_counts.columns = [column, "Count"]
    val_counts[column] = val_counts[column].astype(str)

    fig = px.bar(
        val_counts,
        x=column,
        y="Count",
        text="Count",
        title=f"Top {top_n} Categories in: {column}",
        color="Count",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(xaxis_tickangle=-40, height=420)
    return fig
