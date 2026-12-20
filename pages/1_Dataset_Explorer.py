"""Dataset Explorer Page - Smart CSV Analyzer.

Allows users to inspect, filter, slice, and examine structural characteristics
and column definitions of the loaded dataset.
"""

import streamlit as st
import pandas as pd

from modules.data_loader import format_bytes

st.set_page_config(
    page_title="Dataset Explorer - Smart CSV Analyzer",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Dataset Explorer")
st.markdown("Inspect raw records, filter columns, view data types, and explore tabular structures.")

# Check for loaded dataset
if "df" not in st.session_state or st.session_state["df"] is None:
    st.warning("⚠️ No dataset is currently loaded. Please return to the **Home** page to upload a CSV or load a sample dataset.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
filename: str = st.session_state.get("filename", "dataset.csv")
metadata = st.session_state.get("metadata", {})

# Top KPI Summary Bar
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Active File", filename)
kpi2.metric("Total Rows", f"{len(df):,}")
kpi3.metric("Total Columns", f"{len(df.columns)}")
kpi4.metric("Memory Footprint", metadata.get("memory_formatted", format_bytes(df.memory_usage(deep=True).sum())))
kpi5.metric("Missing Cells", f"{df.isna().sum().sum():,}")

st.divider()

# Tabbed Explorer Interface
tab_preview, tab_columns, tab_filter = st.tabs(["📋 Tabular Data Preview", "🏷️ Column Dictionary", "🔎 Filter & Search"])

with tab_preview:
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 3])
    with col_ctrl1:
        view_mode = st.selectbox(
            "Rows to display",
            ["First N Rows (Head)", "Last N Rows (Tail)", "Random Sample", "All Rows"],
        )
    with col_ctrl2:
        row_limit = st.slider("Row Count", min_value=5, max_value=min(len(df), 500), value=min(len(df), 15), step=5)
    with col_ctrl3:
        all_columns = df.columns.tolist()
        selected_columns = st.multiselect("Select Columns to Display", options=all_columns, default=all_columns)

    if not selected_columns:
        st.warning("Please select at least one column to display.")
    else:
        filtered_view = df[selected_columns]
        if view_mode == "First N Rows (Head)":
            display_df = filtered_view.head(row_limit)
        elif view_mode == "Last N Rows (Tail)":
            display_df = filtered_view.tail(row_limit)
        elif view_mode == "Random Sample":
            display_df = filtered_view.sample(n=min(row_limit, len(df)), random_state=42)
        else:
            display_df = filtered_view

        st.dataframe(display_df, use_container_width=True)
        st.caption(f"Displaying {len(display_df):,} of {len(df):,} total rows across {len(selected_columns)} columns.")

with tab_columns:
    st.subheader("Column Definitions & Data Types")

    col_meta = []
    for col in df.columns:
        col_series = df[col]
        null_count = int(col_series.isna().sum())
        null_pct = round((null_count / len(df) * 100), 2)
        mem_bytes = col_series.memory_usage(deep=True)

        col_meta.append(
            {
                "Column Name": col,
                "Data Type": str(col_series.dtype),
                "Non-Null Count": len(df) - null_count,
                "Null Count": null_count,
                "Null (%)": null_pct,
                "Unique Values": col_series.nunique(dropna=True),
                "Memory Usage": format_bytes(mem_bytes),
                "First Non-Null Value": str(col_series.dropna().iloc[0]) if not col_series.dropna().empty else "None",
            }
        )

    col_meta_df = pd.DataFrame(col_meta)
    st.dataframe(col_meta_df, use_container_width=True)

with tab_filter:
    st.subheader("Filter Rows by Column Value")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        filter_column = st.selectbox("Filter by column:", options=df.columns.tolist())
    with col_f2:
        is_num = pd.api.types.is_numeric_dtype(df[filter_column])
        st.write(f"Type: **{'Numerical' if is_num else 'Categorical / Text'}**")

    if pd.api.types.is_numeric_dtype(df[filter_column]):
        min_val = float(df[filter_column].min())
        max_val = float(df[filter_column].max())
        if min_val != max_val:
            selected_range = st.slider(
                f"Select value range for '{filter_column}':",
                min_value=min_val,
                max_value=max_val,
                value=(min_val, max_val),
            )
            filtered_result = df[
                (df[filter_column] >= selected_range[0]) & (df[filter_column] <= selected_range[1])
            ]
        else:
            filtered_result = df[df[filter_column] == min_val]
    else:
        unique_vals = df[filter_column].dropna().unique().tolist()[:50]
        selected_cats = st.multiselect(
            f"Select category values for '{filter_column}':",
            options=unique_vals,
            default=unique_vals[:min(5, len(unique_vals))],
        )
        if selected_cats:
            filtered_result = df[df[filter_column].isin(selected_cats)]
        else:
            filtered_result = df

    st.write(f"Filtered Results: **{len(filtered_result):,} rows match the criteria**")
    st.dataframe(filtered_result.head(100), use_container_width=True)

# Export Section
st.divider()
csv_data = df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="📥 Download Current Dataset as CSV",
    data=csv_data,
    file_name=f"exported_{filename}",
    mime="text/csv",
)
