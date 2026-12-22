"""Interactive Data Visualization Studio - Smart CSV Analyzer.

Allows users to build custom interactive charts: Line, Bar, Scatter,
Histogram, Box, Pie, Heatmap, and Pair plots with full design customizations.
"""

import streamlit as st
import pandas as pd
import numpy as np

from modules.visualization import (
    create_bar_chart,
    create_box_plot,
    create_heatmap,
    create_histogram,
    create_line_plot,
    create_pair_plot,
    create_pie_chart,
    create_scatter_plot,
)

st.set_page_config(
    page_title="Data Visualization - Smart CSV Analyzer",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Interactive Data Visualization Studio")
st.markdown("Create, customize, and export interactive Plotly charts across all dimensions of your dataset.")

# Check for loaded dataset
if "df" not in st.session_state or st.session_state["df"] is None:
    st.warning("⚠️ No dataset is currently loaded. Please go to the **Home** page to upload a CSV file or load a sample dataset.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
filename: str = st.session_state.get("filename", "dataset.csv")

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
all_cols = df.columns.tolist()

# Layout: Configuration sidebar/column + Chart canvas
ctrl_col, canvas_col = st.columns([1, 2])

with ctrl_col:
    st.subheader("🛠️ Chart Configuration")

    chart_type = st.selectbox(
        "Chart Type:",
        [
            "Line Plot",
            "Bar Chart",
            "Scatter Plot",
            "Histogram",
            "Box Plot",
            "Pie / Donut Chart",
            "Correlation Heatmap",
            "Pair Plot (Scatter Matrix)",
        ],
    )

    st.markdown("---")
    st.markdown("#### 🎯 Dimensions & Axes")

    # Specific options per chart type
    x_col, y_col, color_col, size_col = None, None, None, None
    barmode, orientation = "group", "v"
    nbins, marginal, hole = 30, "box", 0.0
    pair_cols, heatmap_cols = [], []
    corr_method = "pearson"

    if chart_type == "Line Plot":
        x_col = st.selectbox("X-Axis (Time / Category / Number):", options=all_cols)
        y_col = st.selectbox("Y-Axis (Numerical):", options=num_cols if num_cols else all_cols)
        color_col = st.selectbox("Color / Group By (Optional):", options=["None"] + all_cols)

    elif chart_type == "Bar Chart":
        x_col = st.selectbox("Category / X-Axis:", options=all_cols)
        y_col = st.selectbox("Values / Y-Axis (Optional - default is Frequency):", options=["None"] + num_cols)
        color_col = st.selectbox("Color / Group By (Optional):", options=["None"] + all_cols)
        barmode = st.selectbox("Bar Mode:", ["group", "stack", "relative"])
        orientation = st.radio("Orientation:", ["Vertical (v)", "Horizontal (h)"])
        orientation = "v" if "Vertical" in orientation else "h"

    elif chart_type == "Scatter Plot":
        x_col = st.selectbox("X-Axis (Numerical):", options=num_cols if num_cols else all_cols)
        y_col = st.selectbox("Y-Axis (Numerical):", options=num_cols if num_cols else all_cols)
        color_col = st.selectbox("Color Dimension (Optional):", options=["None"] + all_cols)
        size_col = st.selectbox("Size Dimension (Optional):", options=["None"] + num_cols)

    elif chart_type == "Histogram":
        x_col = st.selectbox("Feature to Analyze:", options=num_cols if num_cols else all_cols)
        nbins = st.slider("Number of Bins:", min_value=5, max_value=100, value=30)
        marginal = st.selectbox("Marginal Plot:", ["box", "rug", "None"])
        color_col = st.selectbox("Color / Group By (Optional):", options=["None"] + all_cols)

    elif chart_type == "Box Plot":
        y_col = st.selectbox("Value Column (Numerical):", options=num_cols if num_cols else all_cols)
        x_col = st.selectbox("Group By Category (Optional):", options=["None"] + all_cols)
        color_col = st.selectbox("Color Dimension (Optional):", options=["None"] + all_cols)

    elif chart_type == "Pie / Donut Chart":
        x_col = st.selectbox("Category Names Column:", options=cat_cols if cat_cols else all_cols)
        y_col = st.selectbox("Values Column (Optional - default is Count):", options=["None"] + num_cols)
        hole = st.slider("Donut Hole Size (0 = Full Pie):", min_value=0.0, max_value=0.7, value=0.0, step=0.1)

    elif chart_type == "Correlation Heatmap":
        heatmap_cols = st.multiselect("Select Numerical Features (min 2):", options=num_cols, default=num_cols[:8])
        corr_method = st.radio("Correlation Method:", ["pearson", "spearman", "kendall"])

    elif chart_type == "Pair Plot (Scatter Matrix)":
        pair_cols = st.multiselect("Select Dimensions (min 2):", options=num_cols, default=num_cols[:4])
        color_col = st.selectbox("Color / Class Label (Optional):", options=["None"] + all_cols)

    # Styling and Customization Accordion
    with st.expander("🎨 Chart Styling & Labels"):
        custom_title = st.text_input("Chart Title (leave empty for auto):", value="")
        custom_xlabel = st.text_input("X-Axis Label (optional):", value="")
        custom_ylabel = st.text_input("Y-Axis Label (optional):", value="")
        palette = st.selectbox(
            "Color Palette:",
            ["Plotly", "D3", "Vivid", "Bold", "Safe", "Prism", "Pastel"],
        )
        chart_height = st.slider("Figure Height (px):", min_value=350, max_value=850, value=500, step=50)

with canvas_col:
    st.subheader("📈 Visualization Canvas")

    fig = None
    try:
        if chart_type == "Line Plot":
            fig = create_line_plot(
                df,
                x_col=x_col,
                y_col=y_col,
                color_col=color_col,
                title=custom_title or None,
                x_label=custom_xlabel or None,
                y_label=custom_ylabel or None,
                height=chart_height,
                color_sequence=palette,
            )
        elif chart_type == "Bar Chart":
            fig = create_bar_chart(
                df,
                x_col=x_col,
                y_col=y_col,
                color_col=color_col,
                barmode=barmode,
                orientation=orientation,
                title=custom_title or None,
                x_label=custom_xlabel or None,
                y_label=custom_ylabel or None,
                height=chart_height,
                color_sequence=palette,
            )
        elif chart_type == "Scatter Plot":
            fig = create_scatter_plot(
                df,
                x_col=x_col,
                y_col=y_col,
                color_col=color_col,
                size_col=size_col,
                title=custom_title or None,
                x_label=custom_xlabel or None,
                y_label=custom_ylabel or None,
                height=chart_height,
                color_sequence=palette,
            )
        elif chart_type == "Histogram":
            fig = create_histogram(
                df,
                x_col=x_col,
                nbins=nbins,
                color_col=color_col,
                marginal=marginal,
                title=custom_title or None,
                x_label=custom_xlabel or None,
                y_label=custom_ylabel or None,
                height=chart_height,
                color_sequence=palette,
            )
        elif chart_type == "Box Plot":
            fig = create_box_plot(
                df,
                y_col=y_col,
                x_col=x_col,
                color_col=color_col,
                title=custom_title or None,
                x_label=custom_xlabel or None,
                y_label=custom_ylabel or None,
                height=chart_height,
                color_sequence=palette,
            )
        elif chart_type == "Pie / Donut Chart":
            fig = create_pie_chart(
                df,
                names_col=x_col,
                values_col=y_col,
                hole=hole,
                title=custom_title or None,
                height=chart_height,
            )
        elif chart_type == "Correlation Heatmap":
            fig = create_heatmap(
                df,
                columns=heatmap_cols,
                method=corr_method,
                title=custom_title or None,
                height=chart_height,
            )
        elif chart_type == "Pair Plot (Scatter Matrix)":
            fig = create_pair_plot(
                df,
                columns=pair_cols,
                color_col=color_col,
                title=custom_title or None,
                height=chart_height,
            )

        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)

            # Export controls
            html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
            st.download_button(
                label="📥 Download Chart as Interactive HTML",
                data=html_bytes,
                file_name=f"chart_{chart_type.lower().replace(' ', '_')}.html",
                mime="text/html",
            )
    except Exception as e:
        st.error(f"Error rendering chart: {e}")
