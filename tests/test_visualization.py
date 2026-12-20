"""Unit tests for the visualization module."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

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


@pytest.fixture
def viz_sample_df():
    """Create a sample dataset for visualization tests."""
    return pd.DataFrame(
        {
            "month": ["Jan", "Feb", "Mar", "Apr", "May"],
            "sales": [100, 150, 120, 200, 220],
            "profit": [20, 35, 25, 45, 55],
            "category": ["A", "B", "A", "B", "A"],
            "rating": [4.1, 4.5, 3.8, 4.9, 4.2],
        }
    )


def test_create_line_plot(viz_sample_df):
    """Verify line plot generation."""
    fig = create_line_plot(viz_sample_df, x_col="month", y_col="sales", color_col="category")
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text is not None


def test_create_bar_chart(viz_sample_df):
    """Verify bar chart generation in frequency and values mode."""
    fig_freq = create_bar_chart(viz_sample_df, x_col="category")
    assert isinstance(fig_freq, go.Figure)

    fig_vals = create_bar_chart(viz_sample_df, x_col="category", y_col="sales", barmode="stack")
    assert isinstance(fig_vals, go.Figure)


def test_create_scatter_plot(viz_sample_df):
    """Verify scatter plot generation with color and size dimensions."""
    fig = create_scatter_plot(
        viz_sample_df, x_col="sales", y_col="profit", color_col="category", size_col="rating"
    )
    assert isinstance(fig, go.Figure)


def test_create_histogram(viz_sample_df):
    """Verify histogram generation."""
    fig = create_histogram(viz_sample_df, x_col="sales", nbins=10, marginal="box")
    assert isinstance(fig, go.Figure)


def test_create_box_plot(viz_sample_df):
    """Verify box plot generation."""
    fig = create_box_plot(viz_sample_df, y_col="sales", x_col="category")
    assert isinstance(fig, go.Figure)


def test_create_pie_chart(viz_sample_df):
    """Verify pie and donut chart generation."""
    fig_pie = create_pie_chart(viz_sample_df, names_col="category")
    assert isinstance(fig_pie, go.Figure)

    fig_donut = create_pie_chart(viz_sample_df, names_col="category", values_col="sales", hole=0.4)
    assert isinstance(fig_donut, go.Figure)


def test_create_heatmap(viz_sample_df):
    """Verify correlation heatmap generation."""
    fig = create_heatmap(viz_sample_df, columns=["sales", "profit", "rating"])
    assert isinstance(fig, go.Figure)


def test_create_pair_plot(viz_sample_df):
    """Verify pair plot generation."""
    fig = create_pair_plot(viz_sample_df, columns=["sales", "profit", "rating"], color_col="category")
    assert isinstance(fig, go.Figure)
