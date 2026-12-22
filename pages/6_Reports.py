"""Automated Analysis Reports Page - Smart CSV Analyzer.

Provides one-click generation and export of executive HTML data health reports,
synthesizing EDA diagnostics, statistical profiles, outliers, correlations,
transformation logs, and machine learning summaries.
"""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd

from modules.report_generator import generate_html_report

st.set_page_config(
    page_title="Analysis Reports - Smart CSV Analyzer",
    page_icon="📑",
    layout="wide",
)

st.title("📑 Automated Analysis Report Generator")
st.markdown("Generate and export executive-ready, interactive HTML data health reports.")

# Check for loaded dataset
if "df" not in st.session_state or st.session_state["df"] is None:
    st.warning("⚠️ No dataset is currently loaded. Please return to the **Home** page to upload a CSV file or load a sample dataset.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
filename: str = st.session_state.get("filename", "dataset.csv")
metadata = st.session_state.get("metadata", {})
cleaning_history = st.session_state.get("cleaning_history", [])
ml_results = st.session_state.get("ml_results", None)

col_info1, col_info2, col_info3 = st.columns(3)
col_info1.metric("Active Dataset", filename)
col_info2.metric("Dataset Shape", f"{len(df):,} × {len(df.columns)}")
col_info3.metric("ML Model Available", "Yes" if ml_results else "No (Train in ML Studio)")

st.divider()

# Report Options
col_opt1, col_opt2 = st.columns([2, 1])
with col_opt1:
    custom_title = st.text_input(
        "Custom Report Title (Optional):",
        value=f"Data Analysis & Health Report - {filename}",
    )
with col_opt2:
    st.write("#### Report Sections Included:")
    inc_ml = st.checkbox("Include ML Model Results", value=bool(ml_results), disabled=not bool(ml_results))
    inc_clean = st.checkbox("Include Data Cleaning Audit Trail", value=True)

if st.button("📄 Generate Executive HTML Report", type="primary"):
    with st.spinner("Synthesizing metrics, statistical profiles, and formatting HTML report..."):
        try:
            report_html = generate_html_report(
                df=df,
                filename=filename,
                metadata=metadata,
                cleaning_history=cleaning_history if inc_clean else None,
                ml_results=ml_results if inc_ml else None,
                custom_title=custom_title,
            )
            st.session_state["generated_report"] = report_html
            st.success("Report generated successfully!")
        except Exception as e:
            st.error(f"Error compiling report: {e}")

# If report is generated, provide download and interactive preview
if "generated_report" in st.session_state and st.session_state["generated_report"]:
    report_html = st.session_state["generated_report"]

    st.divider()
    download_filename = f"report_{filename.replace('.csv', '')}.html"
    st.download_button(
        label="📥 Download HTML Report",
        data=report_html.encode("utf-8"),
        file_name=download_filename,
        mime="text/html",
        type="primary",
    )

    st.markdown("### 👁️ Live Report Preview")
    components.html(report_html, height=850, scrolling=True)
