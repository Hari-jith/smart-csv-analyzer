"""Analysis History Page - Smart CSV Analyzer.

Provides historical session tracking stored in SQLite: view past datasets,
inspect cleaning operations, review machine learning runs, and export history.
"""

import streamlit as st
import pandas as pd

from modules.database import (
    clear_all_sessions,
    delete_session,
    get_all_sessions,
    get_session_by_id,
)

st.set_page_config(
    page_title="Analysis History - Smart CSV Analyzer",
    page_icon="📜",
    layout="wide",
)

st.title("📜 Analysis Session History")
st.markdown("Review previous analysis sessions, dataset structural profiles, and transformation logs stored in SQLite.")

sessions = get_all_sessions(limit=100)

if not sessions:
    st.info("ℹ️ No analysis sessions recorded yet. Upload a dataset or load a sample on the Home page to start recording history.")
    st.stop()

# Summary KPI Cards
total_sessions = len(sessions)
unique_files = len(set(s["filename"] for s in sessions))
latest_session = sessions[0]["timestamp"]

kpi1, kpi2, kpi3 = st.columns(3)
kpi1.metric("Total Recorded Sessions", f"{total_sessions}")
kpi2.metric("Distinct Datasets Analyzed", f"{unique_files}")
kpi3.metric("Most Recent Analysis", latest_session)

st.divider()

# Session Table View
search_term = st.text_input("🔍 Search history by filename:", value="")

filtered_sessions = [
    s for s in sessions if search_term.lower() in s["filename"].lower()
] if search_term else sessions

table_records = []
for s in filtered_sessions:
    table_records.append(
        {
            "Session ID": s["id"],
            "Dataset Filename": s["filename"],
            "Timestamp": s["timestamp"],
            "Rows": f"{s['total_rows']:,}",
            "Columns": s["total_columns"],
            "Cleaning Operations": s["cleaning_count"],
            "Model Trained": s["model_trained"],
        }
    )

sessions_df = pd.DataFrame(table_records)
st.dataframe(sessions_df, use_container_width=True)

st.divider()

# Detailed Session Inspector & Actions
col_detail, col_actions = st.columns([2, 1])

with col_detail:
    st.subheader("🔎 Detailed Session Inspection")
    session_ids = [s["id"] for s in sessions]
    selected_id = st.selectbox("Select Session ID to inspect:", options=session_ids)

    selected_session = get_session_by_id(selected_id)
    if selected_session:
        st.markdown(f"#### 📁 Dataset: **{selected_session['filename']}**")
        st.write(
            f"- **Timestamp:** {selected_session['timestamp']}\n"
            f"- **Dimensions:** {selected_session['total_rows']:,} rows × {selected_session['total_columns']} columns\n"
            f"- **Model Trained:** `{selected_session['model_trained']}`\n"
            f"- **Summary:** {selected_session['analysis_summary']}"
        )

        st.markdown("##### Cleaning Operations Log")
        if selected_session["cleaning_operations"]:
            for op in selected_session["cleaning_operations"]:
                st.markdown(f"- {op}")
        else:
            st.caption("No cleaning operations logged for this session.")

with col_actions:
    st.subheader("⚙️ History Management")

    if st.button(f"🗑️ Delete Session #{selected_id}"):
        if delete_session(selected_id):
            st.success(f"Deleted Session #{selected_id}.")
            st.rerun()

    st.write("---")

    # Clear entire history
    with st.expander("⚠️ Danger Zone: Clear All History"):
        st.warning("This will permanently delete all recorded analysis sessions from SQLite.")
        if st.button("Confirm Clear All Sessions", type="primary"):
            clear_all_sessions()
            st.success("All session records cleared.")
            st.rerun()

    st.write("---")
    # Export History as CSV
    history_csv = sessions_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Export History as CSV",
        data=history_csv,
        file_name="analysis_sessions_history.csv",
        mime="text/csv",
        use_container_width=True,
    )
