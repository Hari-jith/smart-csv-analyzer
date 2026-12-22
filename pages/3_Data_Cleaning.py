"""Data Cleaning Workbench - Smart CSV Analyzer.

Provides an interactive GUI to clean tabular datasets: deduplication,
missing value imputation, IQR outlier pruning, column renaming, type casting,
and column dropping, updating the working dataset dynamically with full audit trails.
"""

from datetime import datetime
import streamlit as st
import pandas as pd
import numpy as np

from modules.data_loader import format_bytes, get_dataset_metadata
from modules.database import save_session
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

st.set_page_config(
    page_title="Data Cleaning - Smart CSV Analyzer",
    page_icon="🧹",
    layout="wide",
)

st.title("🧹 Interactive Data Cleaning Workbench")
st.markdown("Apply transformations, handle missingness, clean outliers, and cast types on your dataset.")

# Verify active dataset
if "df" not in st.session_state or st.session_state["df"] is None:
    st.warning("⚠️ No dataset is currently loaded. Please go to the **Home** page to upload a CSV file or load a sample dataset.")
    st.stop()

# Ensure cleaning history exists
if "cleaning_history" not in st.session_state:
    st.session_state["cleaning_history"] = []

df: pd.DataFrame = st.session_state["df"]
filename: str = st.session_state.get("filename", "dataset.csv")

# Record operation in audit log and refresh metadata
def apply_update(new_df: pd.DataFrame, message: str) -> None:
    st.session_state["df"] = new_df
    st.session_state["metadata"] = get_dataset_metadata(new_df)
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state["cleaning_history"].append(f"[{timestamp}] {message}")
    save_session(
        filename=filename,
        total_rows=len(new_df),
        total_columns=len(new_df.columns),
        cleaning_operations=st.session_state["cleaning_history"],
        analysis_summary=f"Cleaned dataset: {len(new_df)} rows remaining.",
    )
    st.success(message)
    st.rerun()


# Top KPI Banner & Reset Control
col_kpi1, col_kpi2, col_kpi3, col_kpi4, col_reset = st.columns([2, 2, 2, 2, 2])
col_kpi1.metric("Rows", f"{len(df):,}")
col_kpi2.metric("Columns", f"{len(df.columns)}")
col_kpi3.metric("Missing Cells", f"{df.isna().sum().sum():,}")
col_kpi4.metric("Duplicates", f"{df.duplicated().sum():,}")

with col_reset:
    st.write(" ")
    if st.button("⏪ Reset to Original Data", use_container_width=True, type="secondary"):
        if st.session_state.get("raw_df") is not None:
            raw_copy = st.session_state["raw_df"].copy()
            st.session_state["df"] = raw_copy
            st.session_state["metadata"] = get_dataset_metadata(raw_copy)
            st.session_state["cleaning_history"].append(
                f"[{datetime.now().strftime('%H:%M:%S')}] Reset dataset to original uploaded state."
            )
            st.success("Dataset successfully restored to its original state.")
            st.rerun()

st.divider()

# Workbench Tabs
tab_missing, tab_dups, tab_outliers, tab_cols = st.tabs(
    [
        "❓ Handle Missing Values",
        "👥 Deduplication",
        "🚨 Outlier Removal (IQR)",
        "🏷️ Column Operations",
    ]
)

# -------------------------------------------------------------
# TAB 1: Handle Missing Values
# -------------------------------------------------------------
with tab_missing:
    st.subheader("Missing Value Treatments")

    opt_choice = st.radio(
        "Select Missing Treatment Method:",
        [
            "Drop Rows with Missing Values",
            "Impute Numerical Columns (Mean / Median / Custom)",
            "Impute Categorical Columns (Mode / Custom)",
        ],
        horizontal=True,
    )

    if opt_choice == "Drop Rows with Missing Values":
        col_dr1, col_dr2 = st.columns(2)
        with col_dr1:
            drop_how = st.selectbox("Drop Condition", ["any (drop if at least 1 missing)", "all (drop if entire row missing)"])
            how_val = "any" if "any" in drop_how else "all"
        with col_dr2:
            subset_cols = st.multiselect("Evaluate specific columns only (leave empty for all)", options=df.columns.tolist())
            subset_val = subset_cols if subset_cols else None

        if st.button("⚡ Apply Missing Row Dropping", type="primary"):
            try:
                new_df, msg, _ = drop_missing_rows(df, how=how_val, subset=subset_val)
                apply_update(new_df, msg)
            except Exception as e:
                st.error(f"Error dropping rows: {e}")

    elif opt_choice == "Impute Numerical Columns (Mean / Median / Custom)":
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        num_cols_with_na = [c for c in num_cols if df[c].isna().sum() > 0]

        if not num_cols:
            st.info("No numerical columns found in the dataset.")
        else:
            col_im1, col_im2, col_im3 = st.columns(3)
            with col_im1:
                col_to_impute = st.selectbox(
                    "Select Numerical Column:",
                    options=num_cols,
                    index=num_cols.index(num_cols_with_na[0]) if num_cols_with_na else 0,
                )
                missing_in_col = int(df[col_to_impute].isna().sum())
                st.caption(f"Missing in '{col_to_impute}': **{missing_in_col}**")
            with col_im2:
                num_strat = st.selectbox("Imputation Strategy:", ["mean", "median", "custom"])
            with col_im3:
                custom_num = 0.0
                if num_strat == "custom":
                    custom_num = st.number_input("Custom Replacement Value:", value=0.0)

            if st.button(f"⚡ Impute '{col_to_impute}'", type="primary"):
                try:
                    new_df, msg = impute_numerical(
                        df, column=col_to_impute, strategy=num_strat, custom_value=custom_num
                    )
                    apply_update(new_df, msg)
                except Exception as e:
                    st.error(f"Imputation failed: {e}")

    elif opt_choice == "Impute Categorical Columns (Mode / Custom)":
        cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        cat_cols_with_na = [c for c in cat_cols if df[c].isna().sum() > 0]

        if not cat_cols:
            st.info("No categorical columns found in the dataset.")
        else:
            col_ic1, col_ic2, col_ic3 = st.columns(3)
            with col_ic1:
                col_to_impute_cat = st.selectbox(
                    "Select Categorical Column:",
                    options=cat_cols,
                    index=cat_cols.index(cat_cols_with_na[0]) if cat_cols_with_na else 0,
                )
                missing_in_cat = int(df[col_to_impute_cat].isna().sum())
                st.caption(f"Missing in '{col_to_impute_cat}': **{missing_in_cat}**")
            with col_ic2:
                cat_strat = st.selectbox("Imputation Strategy:", ["mode", "custom"])
            with col_ic3:
                custom_text = "Missing"
                if cat_strat == "custom":
                    custom_text = st.text_input("Custom Replacement String:", value="Missing")

            if st.button(f"⚡ Impute '{col_to_impute_cat}'", type="primary"):
                try:
                    new_df, msg = impute_categorical(
                        df, column=col_to_impute_cat, strategy=cat_strat, custom_value=custom_text
                    )
                    apply_update(new_df, msg)
                except Exception as e:
                    st.error(f"Imputation failed: {e}")


# -------------------------------------------------------------
# TAB 2: Deduplication
# -------------------------------------------------------------
with tab_dups:
    st.subheader("Remove Duplicate Records")
    current_dups = int(df.duplicated().sum())
    st.info(f"Current exact duplicate rows: **{current_dups}**")

    col_dp1, col_dp2 = st.columns(2)
    with col_dp1:
        dup_subset = st.multiselect("Check duplicates based on subset of columns (empty = all):", options=df.columns.tolist())
        subset_param = dup_subset if dup_subset else None
    with col_dp2:
        keep_rule = st.selectbox("Which occurrence to keep?", ["first", "last"])

    if st.button("⚡ Remove Duplicates", type="primary"):
        new_df, msg, _ = remove_duplicates(df, subset=subset_param, keep=keep_rule)
        apply_update(new_df, msg)


# -------------------------------------------------------------
# TAB 3: Outlier Removal (IQR)
# -------------------------------------------------------------
with tab_outliers:
    st.subheader("Filter Outliers with Interquartile Range")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if not num_cols:
        st.info("No numerical features available for outlier filtering.")
    else:
        col_out1, col_out2 = st.columns(2)
        with col_out1:
            outlier_col = st.selectbox("Numerical Column to clean:", options=num_cols)
        with col_out2:
            outlier_k = st.slider("IQR Multiplier (Threshold):", min_value=1.0, max_value=3.0, value=1.5, step=0.25)

        # Calculate preview
        series = df[outlier_col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        low_b = q1 - outlier_k * iqr
        upp_b = q3 + outlier_k * iqr
        flagged = int(((df[outlier_col] < low_b) | (df[outlier_col] > upp_b)).sum())

        st.caption(f"Bounds for '{outlier_col}': **[{low_b:.2f}, {upp_b:.2f}]** | Rows outside bounds: **{flagged}**")

        if st.button(f"⚡ Prune Outliers from '{outlier_col}'", type="primary"):
            new_df, msg, _ = remove_outliers_iqr(df, column=outlier_col, factor=outlier_k)
            apply_update(new_df, msg)


# -------------------------------------------------------------
# TAB 4: Column Operations
# -------------------------------------------------------------
with tab_cols:
    st.subheader("Rename, Cast Type, or Drop Columns")

    op_col1, op_col2, op_col3 = st.columns(3)

    # 1. Rename Column
    with op_col1:
        st.markdown("#### ✏️ Rename Column")
        col_to_rename = st.selectbox("Select column to rename:", options=df.columns.tolist(), key="rename_sel")
        new_col_name = st.text_input("New column name:", value=col_to_rename, key="rename_input")
        if st.button("Apply Rename"):
            try:
                new_df, msg = rename_column(df, col_to_rename, new_col_name)
                apply_update(new_df, msg)
            except Exception as e:
                st.error(f"Rename failed: {e}")

    # 2. Cast Type
    with op_col2:
        st.markdown("#### 🔄 Cast Column Type")
        col_to_cast = st.selectbox("Select column to cast:", options=df.columns.tolist(), key="cast_sel")
        current_type = str(df[col_to_cast].dtype)
        st.caption(f"Current dtype: `{current_type}`")
        target_type = st.selectbox(
            "New Target Type:",
            ["integer", "float", "string", "category", "datetime", "boolean"],
            key="cast_target",
        )
        if st.button("Apply Type Cast"):
            try:
                new_df, msg = cast_column_type(df, col_to_cast, target_type)
                apply_update(new_df, msg)
            except Exception as e:
                st.error(f"Type cast failed: {e}")

    # 3. Drop Columns
    with op_col3:
        st.markdown("#### 🗑️ Drop Columns")
        cols_to_drop = st.multiselect("Select column(s) to remove:", options=df.columns.tolist(), key="drop_sel")
        if st.button("Drop Selected Columns", type="primary"):
            try:
                new_df, msg = drop_columns(df, cols_to_drop)
                apply_update(new_df, msg)
            except Exception as e:
                st.error(f"Drop columns failed: {e}")

# -------------------------------------------------------------
# Audit Trail & Cleaned Dataset Export
# -------------------------------------------------------------
st.divider()

col_hist, col_export = st.columns([3, 2])
with col_hist:
    with st.expander("📜 Cleaning Operations Audit Trail", expanded=bool(st.session_state["cleaning_history"])):
        if st.session_state["cleaning_history"]:
            for entry in st.session_state["cleaning_history"]:
                st.markdown(f"- {entry}")
        else:
            st.write("No cleaning operations applied yet in this session.")

with col_export:
    st.write("#### 💾 Export Cleaned Dataset")
    cleaned_csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Cleaned Dataset (CSV)",
        data=cleaned_csv,
        file_name=f"cleaned_{filename}",
        mime="text/csv",
        use_container_width=True,
    )

st.markdown("#### Preview of Working Dataset")
st.dataframe(df.head(15), use_container_width=True)
