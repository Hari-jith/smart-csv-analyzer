"""Automated EDA Page - Smart CSV Analyzer.

Provides automated exploratory data analysis including descriptive statistics,
missingness breakdown, duplicate detection, feature distributions,
correlation heatmaps, and IQR-based outlier detection.
"""

import streamlit as st
import pandas as pd
import numpy as np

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

st.set_page_config(
    page_title="Automated EDA - Smart CSV Analyzer",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Automated Exploratory Data Analysis (EDA)")
st.markdown("Comprehensive automated statistical profiling, distributions, correlations, and anomaly diagnostics.")

# Verify active dataset
if "df" not in st.session_state or st.session_state["df"] is None:
    st.warning("⚠️ No dataset is currently loaded. Please go to the **Home** page to upload a CSV file or load a sample dataset.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
filename: str = st.session_state.get("filename", "dataset.csv")

# Quick dataset banner
st.info(f"Analyzing dataset: **{filename}** ({len(df):,} rows × {len(df.columns)} columns)")

# EDA Tabs
tab_stats, tab_missing, tab_dist, tab_corr, tab_outliers = st.tabs(
    [
        "📊 Descriptive Statistics",
        "❓ Missing & Duplicates",
        "📉 Feature Distributions",
        "🔗 Correlation Matrix",
        "🚨 Outlier Detection (IQR)",
    ]
)

# -------------------------------------------------------------
# TAB 1: Descriptive Statistics
# -------------------------------------------------------------
with tab_stats:
    st.subheader("Statistical Profiling")
    stat_summaries = get_statistical_summary(df)

    st.markdown("#### Numerical Features Summary")
    if not stat_summaries["numerical"].empty:
        st.dataframe(stat_summaries["numerical"], use_container_width=True)
    else:
        st.info("No numerical features found in this dataset.")

    st.markdown("#### Categorical & Text Features Summary")
    if not stat_summaries["categorical"].empty:
        st.dataframe(stat_summaries["categorical"], use_container_width=True)
    else:
        st.info("No categorical features found in this dataset.")

    st.markdown("#### Unique Values & Cardinality")
    unique_df = get_unique_counts(df)
    st.dataframe(unique_df, use_container_width=True)


# -------------------------------------------------------------
# TAB 2: Missing Values & Duplicates
# -------------------------------------------------------------
with tab_missing:
    col_m1, col_m2 = st.columns([3, 2])

    with col_m1:
        st.subheader("Missing Value Diagnostics")
        missing_df = get_missing_values_summary(df)
        st.dataframe(missing_df, use_container_width=True)

    with col_m2:
        st.subheader("Duplicate Records")
        dup_count, dup_pct, dup_df = detect_duplicates(df)
        st.metric("Total Duplicate Rows", f"{dup_count:,}", f"{dup_pct}% of dataset")
        if dup_count > 0:
            st.warning(f"Detected {dup_count} duplicate rows.")
            with st.expander("Inspect Duplicate Rows"):
                st.dataframe(dup_df.head(50), use_container_width=True)
        else:
            st.success("No duplicate records detected!")

    st.divider()
    st.subheader("Missing Values Chart")
    fig_missing = plot_missing_values(missing_df)
    st.plotly_chart(fig_missing, use_container_width=True)


# -------------------------------------------------------------
# TAB 3: Feature Distributions
# -------------------------------------------------------------
with tab_dist:
    st.subheader("Feature Distributions & Frequencies")

    dist_col1, dist_col2 = st.columns(2)

    # Numerical distribution
    with dist_col1:
        st.markdown("#### Numerical Distribution (Histogram + Box Plot)")
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            selected_num = st.selectbox("Select numerical column:", options=num_cols, key="dist_num")
            fig_num = plot_numerical_distribution(df, selected_num)
            st.plotly_chart(fig_num, use_container_width=True)
        else:
            st.info("No numerical features available for distribution plotting.")

    # Categorical distribution
    with dist_col2:
        st.markdown("#### Categorical Frequency Distribution")
        cat_cols = df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
        if cat_cols:
            selected_cat = st.selectbox("Select categorical column:", options=cat_cols, key="dist_cat")
            top_n = st.slider("Max categories to show:", min_value=5, max_value=30, value=10)
            fig_cat = plot_categorical_frequency(df, selected_cat, top_n=top_n)
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("No categorical features available for frequency plotting.")


# -------------------------------------------------------------
# TAB 4: Correlation Matrix
# -------------------------------------------------------------
with tab_corr:
    st.subheader("Feature Correlation Analysis")

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) < 2:
        st.warning("At least two numerical columns are required to generate a correlation matrix.")
    else:
        col_c1, col_c2 = st.columns([1, 3])
        with col_c1:
            method = st.radio("Correlation Method:", ["pearson", "spearman", "kendall"], horizontal=True)

        corr_matrix, corr_pairs = get_correlation_matrix(df, method=method)

        fig_corr = plot_correlation_heatmap(corr_matrix)
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("#### Strongest Feature Relationships")
        if not corr_pairs.empty:
            st.dataframe(corr_pairs.head(10), use_container_width=True)


# -------------------------------------------------------------
# TAB 5: Outlier Detection (IQR Method)
# -------------------------------------------------------------
with tab_outliers:
    st.subheader("Outlier Detection using Interquartile Range (IQR)")
    st.markdown(
        """
        The **IQR Method** flags data points that fall below $Q_1 - k \\times IQR$ or above $Q_3 + k \\times IQR$.
        Standard threshold $k = 1.5$ identifies mild and extreme outliers; $k = 3.0$ identifies extreme anomalies.
        """
    )

    factor = st.slider("IQR Multiplier ($k$):", min_value=1.0, max_value=3.5, value=1.5, step=0.25)
    outlier_summary, outlier_records = detect_outliers_iqr(df, factor=factor)

    if not outlier_summary.empty:
        st.markdown("#### Outlier Summary Table")
        st.dataframe(outlier_summary, use_container_width=True)

        # Inspect specific column outliers
        cols_with_outliers = [c for c in outlier_summary["Column"] if c in outlier_records]
        if cols_with_outliers:
            st.divider()
            inspect_col = st.selectbox("Inspect flagged outlier rows for column:", options=cols_with_outliers)
            flagged_rows = outlier_records[inspect_col]
            st.warning(f"Found **{len(flagged_rows)} outlier rows** for '{inspect_col}'.")
            st.dataframe(flagged_rows.head(50), use_container_width=True)
        else:
            st.success(f"No outliers detected in any numerical column with $k = {factor}$.")
    else:
        st.info("No numerical features available for outlier analysis.")
