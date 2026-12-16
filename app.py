"""Smart CSV Analyzer - Main Application Entrypoint.

Provides the dashboard homepage, CSV file uploader, sample dataset loader,
and global session state management.
"""

from pathlib import Path
import streamlit as st
import pandas as pd

from modules.data_loader import format_bytes, get_dataset_metadata, load_csv
from modules.database import get_all_sessions, save_session

# Page configuration
st.set_page_config(
    page_title="Smart CSV Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .badge-info {
        background-color: #DBEAFE;
        color: #1E40AF;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    """Initialize default session state keys if not already present."""
    if "df" not in st.session_state:
        st.session_state["df"] = None
    if "raw_df" not in st.session_state:
        st.session_state["raw_df"] = None
    if "filename" not in st.session_state:
        st.session_state["filename"] = None
    if "metadata" not in st.session_state:
        st.session_state["metadata"] = None
    if "cleaning_history" not in st.session_state:
        st.session_state["cleaning_history"] = []


def clear_active_dataset() -> None:
    """Reset the current dataset from session state."""
    st.session_state["df"] = None
    st.session_state["raw_df"] = None
    st.session_state["filename"] = None
    st.session_state["metadata"] = None
    st.session_state["cleaning_history"] = []


def render_sidebar() -> None:
    """Render the sidebar branding and status indicator."""
    with st.sidebar:
        st.title("📊 Smart CSV Analyzer")
        st.caption("Intelligent Exploratory Data Analysis & Machine Learning")
        st.divider()

        st.subheader("Current Dataset")
        if st.session_state["df"] is not None:
            st.success(f"📁 **{st.session_state['filename']}**")
            st.write(
                f"- **Rows:** {st.session_state['metadata']['total_rows']:,}\n"
                f"- **Cols:** {st.session_state['metadata']['total_columns']}\n"
                f"- **Memory:** {st.session_state['metadata']['memory_formatted']}"
            )
            if st.button("🔄 Reset / Clear Dataset", use_container_width=True):
                clear_active_dataset()
                st.rerun()
        else:
            st.info("No dataset currently active. Upload a CSV file or load a sample dataset on the Home page.")

        st.divider()
        st.markdown(
            """
            **Available Modules:**
            - 🏠 **Home** (Upload & Overview)
            - 🔍 **Dataset Explorer**
            - 📈 **Automated EDA**
            - 🧹 **Data Cleaning**
            - 📊 **Data Visualization**
            - 🤖 **Machine Learning**
            - 📑 **Reports**
            - 📜 **Analysis History**
            """
        )
        st.caption("Version 1.0.0 | Production Release")


def render_home_page() -> None:
    """Render the main homepage with overview and upload handlers."""
    st.markdown('<div class="main-title">Smart CSV Analyzer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">A unified analytical workspace to upload, explore, clean, visualize, and model tabular CSV datasets.</div>',
        unsafe_allow_html=True,
    )

    # Dataset Source Selector
    tab_upload, tab_sample = st.tabs(["📤 Upload CSV File", "🧪 Load Sample Dataset"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Choose a CSV file from your computer",
            type=["csv"],
            help="Supports standard comma, semicolon, tab, and other common delimiter formats.",
        )

        with st.expander("⚙️ Advanced Parsing Options (Optional)"):
            col_adv1, col_adv2 = st.columns(2)
            with col_adv1:
                delimiter_option = st.selectbox(
                    "Delimiter",
                    ["Auto-detect", "Comma (,)", "Semicolon (;)", "Tab (\\t)", "Pipe (|)"],
                )
            with col_adv2:
                encoding_option = st.selectbox(
                    "Encoding",
                    ["Auto-detect", "UTF-8", "Latin-1 (ISO-8859-1)", "CP1252"],
                )

        if uploaded_file is not None:
            # Map parsing options
            delimiters_map = {
                "Comma (,)": ",",
                "Semicolon (;)": ";",
                "Tab (\\t)": "\t",
                "Pipe (|)": "|",
            }
            encodings_map = {
                "UTF-8": "utf-8",
                "Latin-1 (ISO-8859-1)": "latin1",
                "CP1252": "cp1252",
            }

            sep = delimiters_map.get(delimiter_option, None)
            enc = encodings_map.get(encoding_option, None)

            try:
                with st.spinner("Parsing and analyzing dataset structure..."):
                    df, metadata = load_csv(uploaded_file, delimiter=sep, encoding=enc)
                    st.session_state["df"] = df
                    st.session_state["raw_df"] = df.copy()
                    st.session_state["filename"] = uploaded_file.name
                    st.session_state["metadata"] = metadata
                    session_id = save_session(
                        filename=uploaded_file.name,
                        total_rows=metadata["total_rows"],
                        total_columns=metadata["total_columns"],
                        analysis_summary=f"Uploaded CSV with {len(metadata['numerical_columns'])} numerical and {len(metadata['categorical_columns'])} categorical features.",
                    )
                    st.session_state["session_id"] = session_id
                st.success(f"Successfully loaded '{uploaded_file.name}'!")
            except Exception as e:
                st.error(f"Error parsing uploaded CSV: {e}")

    with tab_sample:
        st.write("Test the application instantly using bundled demonstration datasets:")
        sample_col1, sample_col2 = st.columns(2)

        with sample_col1:
            st.markdown("##### 👥 HR & Workplace Analytics")
            st.caption("Ideal for regression modeling (predicting Salary).")
            sample_emp_path = Path("sample_data/sample_employees.csv")
            if sample_emp_path.exists():
                if st.button("📊 Load Employee Dataset", type="primary", use_container_width=True):
                    try:
                        df, metadata = load_csv(sample_emp_path)
                        st.session_state["df"] = df
                        st.session_state["raw_df"] = df.copy()
                        st.session_state["filename"] = "sample_employees.csv"
                        st.session_state["metadata"] = metadata
                        session_id = save_session(
                            filename="sample_employees.csv",
                            total_rows=metadata["total_rows"],
                            total_columns=metadata["total_columns"],
                            analysis_summary="Loaded bundled sample employee dataset.",
                        )
                        st.session_state["session_id"] = session_id
                        st.success("Loaded 'sample_employees.csv' successfully!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error loading employee dataset: {e}")

        with sample_col2:
            st.markdown("##### 📱 Customer Churn Analytics")
            st.caption("Ideal for classification modeling (predicting Churn).")
            sample_churn_path = Path("sample_data/sample_churn.csv")
            if sample_churn_path.exists():
                if st.button("📊 Load Churn Dataset", type="primary", use_container_width=True):
                    try:
                        df, metadata = load_csv(sample_churn_path)
                        st.session_state["df"] = df
                        st.session_state["raw_df"] = df.copy()
                        st.session_state["filename"] = "sample_churn.csv"
                        st.session_state["metadata"] = metadata
                        session_id = save_session(
                            filename="sample_churn.csv",
                            total_rows=metadata["total_rows"],
                            total_columns=metadata["total_columns"],
                            analysis_summary="Loaded bundled telecom customer churn dataset.",
                        )
                        st.session_state["session_id"] = session_id
                        st.success("Loaded 'sample_churn.csv' successfully!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error loading churn dataset: {e}")

    st.divider()

    # If dataset is loaded, display dataset overview summary
    if st.session_state["df"] is not None:
        df: pd.DataFrame = st.session_state["df"]
        metadata = st.session_state["metadata"]

        st.subheader("📋 Dataset Overview & Structural Summary")

        # Top KPI Metrics Cards
        kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
        kpi1.metric("Total Rows", f"{metadata['total_rows']:,}")
        kpi2.metric("Total Columns", f"{metadata['total_columns']}")
        kpi3.metric("Numerical Columns", f"{len(metadata['numerical_columns'])}")
        kpi4.metric("Categorical Columns", f"{len(metadata['categorical_columns'])}")
        kpi5.metric("Memory Footprint", f"{metadata['memory_formatted']}")

        # Secondary info row
        sec1, sec2, sec3 = st.columns(3)
        with sec1:
            st.info(f"Missing Values: **{metadata['missing_cells']}** ({metadata['missing_percentage']}%)")
        with sec2:
            st.info(f"Duplicate Rows: **{metadata['duplicate_rows']}** ({metadata['duplicate_percentage']}%)")
        with sec3:
            st.info(f"Active File: **{st.session_state['filename']}**")

        # Data preview tabs
        st.markdown("#### 🔍 Data Preview")
        preview_tab1, preview_tab2, preview_tab3 = st.tabs(["First 5 Rows", "Last 5 Rows", "Column Catalog"])

        with preview_tab1:
            st.dataframe(df.head(5), use_container_width=True)

        with preview_tab2:
            st.dataframe(df.tail(5), use_container_width=True)

        with preview_tab3:
            st.dataframe(metadata["columns_overview"], use_container_width=True)

        # Quick CSV Download
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Working Dataset (CSV)",
            data=csv_bytes,
            file_name=f"processed_{st.session_state['filename']}",
            mime="text/csv",
        )
    else:
        # Informational Cards for New Users
        st.subheader("💡 What you can do with Smart CSV Analyzer")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(
                """
                **Automated EDA**
                - Instant statistical distributions
                - Missing value heatmap & counts
                - Automatic outlier detection (IQR)
                - Correlation matrices
                """
            )
        with col2:
            st.markdown(
                """
                **Interactive Cleaning**
                - Handle missing values dynamically
                - Deduplicate records in one click
                - Outlier removal and type casting
                - Column renaming and filtering
                """
            )
        with col3:
            st.markdown(
                """
                **Machine Learning & Reports**
                - Auto-detect regression vs classification
                - Train Scikit-Learn models with zero leakage
                - Model metrics (RMSE, R², F1, Confusion Matrix)
                - Export self-contained HTML reports
                """
            )


    # Recent Analysis History Dashboard Section
    st.divider()
    st.subheader("📜 Recent Analysis Sessions")
    recent_sessions = get_all_sessions(limit=5)
    if recent_sessions:
        recent_data = []
        for s in recent_sessions:
            recent_data.append(
                {
                    "ID": s["id"],
                    "Dataset": s["filename"],
                    "Timestamp": s["timestamp"],
                    "Rows": f"{s['total_rows']:,}",
                    "Columns": s["total_columns"],
                    "Cleaning Ops": s["cleaning_count"],
                    "Model": s["model_trained"],
                }
            )
        st.dataframe(pd.DataFrame(recent_data), use_container_width=True)
    else:
        st.caption("No historical sessions recorded yet. Upload a dataset to begin tracking.")


def main() -> None:
    """Main application runner."""
    init_session_state()
    render_sidebar()
    render_home_page()


if __name__ == "__main__":
    main()
