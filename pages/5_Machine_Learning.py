"""Machine Learning Studio - Smart CSV Analyzer.

Provides zero-leakage scikit-learn model training, automatic problem detection
(Regression vs Classification), evaluation metrics, confusion matrix,
actual-vs-predicted diagnostics, and feature importance analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np

from modules.ml_models import (
    detect_problem_type,
    get_available_models,
    train_and_evaluate,
)
from modules.database import save_session

st.set_page_config(
    page_title="Machine Learning - Smart CSV Analyzer",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Automated Machine Learning Studio")
st.markdown("Train, evaluate, and diagnose Scikit-Learn models with zero data leakage.")

# Check for loaded dataset
if "df" not in st.session_state or st.session_state["df"] is None:
    st.warning("⚠️ No dataset is currently loaded. Please return to the **Home** page to upload a CSV file or load a sample dataset.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
filename: str = st.session_state.get("filename", "dataset.csv")

st.info(f"Active dataset: **{filename}** ({len(df):,} rows × {len(df.columns)} columns)")

# 1. Target Selection
col_t1, col_t2 = st.columns([2, 1])
with col_t1:
    target_col = st.selectbox(
        "🎯 Select Target Variable (Y):",
        options=df.columns.tolist(),
        index=len(df.columns) - 1,
        help="The column you want the machine learning model to predict.",
    )

auto_type = detect_problem_type(df, target_col)

with col_t2:
    st.write(" ")
    override_type = st.radio(
        "Detected Problem Type:",
        ["Regression", "Classification"],
        index=0 if auto_type == "regression" else 1,
        horizontal=True,
        help="Automatically detected based on target dtype and cardinality. You can override if needed.",
    )
    problem_type = override_type.lower()

# 2. Features and Model Selection
col_cfg1, col_cfg2 = st.columns(2)

with col_cfg1:
    available_features = [c for c in df.columns if c != target_col]
    selected_features = st.multiselect(
        "Select Predictor Features (X):",
        options=available_features,
        default=available_features,
        help="Select which columns to feed into the model.",
    )

with col_cfg2:
    model_choices = get_available_models(problem_type)
    selected_model = st.selectbox(
        "Select Algorithm:",
        options=model_choices,
        help="Algorithms curated specifically for this problem type.",
    )

# 3. Hyperparameters and Train/Test Split
with st.expander("⚙️ Train-Test Split & Hyperparameters"):
    col_hp1, col_hp2, col_hp3 = st.columns(3)
    with col_hp1:
        test_size = st.slider("Test Set Split Ratio:", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    with col_hp2:
        random_seed = st.number_input("Random Seed:", value=42, step=1)
    with col_hp3:
        max_depth = None
        if "Tree" in selected_model or "Forest" in selected_model:
            depth_input = st.number_input("Max Tree Depth (0 = None):", min_value=0, max_value=50, value=0)
            if depth_input > 0:
                max_depth = int(depth_input)

st.divider()

# 4. Training Trigger
if st.button(f"🚀 Train & Evaluate {selected_model}", type="primary"):
    if not selected_features:
        st.error("Please select at least one predictor feature.")
    else:
        with st.spinner(f"Fitting zero-leakage pipeline and training {selected_model}..."):
            try:
                results = train_and_evaluate(
                    df=df,
                    target_column=target_col,
                    feature_columns=selected_features,
                    model_name=selected_model,
                    test_size=test_size,
                    random_state=random_seed,
                    max_depth=max_depth,
                )
                st.session_state["ml_results"] = results
                # Persist session to SQLite
                m_str = (
                    f"R²: {results['metrics']['R2_Score']}"
                    if results["problem_type"] == "regression"
                    else f"Acc: {results['metrics']['Accuracy'] * 100:.1f}%"
                )
                save_session(
                    filename=filename,
                    total_rows=len(df),
                    total_columns=len(df.columns),
                    cleaning_operations=st.session_state.get("cleaning_history", []),
                    analysis_summary=f"Trained {selected_model} on target '{target_col}'.",
                    model_trained=f"{selected_model} ({m_str})",
                )
                st.success("Model trained and evaluated successfully!")
            except Exception as e:
                st.error(f"Training failed: {e}")

# 5. Results & Metrics Display
if "ml_results" in st.session_state and st.session_state["ml_results"]:
    res = st.session_state["ml_results"]
    metrics = res["metrics"]

    st.subheader(f"📊 Model Performance: {res['model_name']}")
    st.caption(f"Evaluated on {res['test_samples']} holdout test samples (Trained on {res['train_samples']} samples).")

    if res["problem_type"] == "regression":
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("R² Score", f"{metrics['R2_Score']:.4f}")
        m2.metric("RMSE", f"{metrics['RMSE']:.4f}")
        m3.metric("MAE", f"{metrics['MAE']:.4f}")
        m4.metric("MSE", f"{metrics['MSE']:.4f}")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['Accuracy'] * 100:.2f}%")
        m2.metric("F1-Score", f"{metrics['F1_Score']:.4f}")
        m3.metric("Precision", f"{metrics['Precision']:.4f}")
        m4.metric("Recall", f"{metrics['Recall']:.4f}")

    # Visual Diagnostics
    st.divider()
    col_d1, col_d2 = st.columns(2)

    with col_d1:
        st.markdown("#### Diagnostic Chart")
        st.plotly_chart(res["diagnostic_chart"], use_container_width=True)

    with col_d2:
        st.markdown("#### Feature Importance Analysis")
        if res["importance_chart"] is not None:
            st.plotly_chart(res["importance_chart"], use_container_width=True)
        else:
            st.info("Feature importance is not directly applicable for this model configuration.")

    # Predictions Preview
    st.markdown("#### 🔍 Holdout Test Predictions Preview")
    st.dataframe(res["predictions_preview"], use_container_width=True)
