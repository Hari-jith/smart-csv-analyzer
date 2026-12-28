"""Visualization Engine for Smart CSV Analyzer.

Provides functions to generate customized interactive Plotly charts:
Line plots, Bar charts, Scatter plots, Histograms, Box plots,
Pie charts, Heatmaps, and Pair plots (Scatter Matrices).
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def create_line_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    height: int = 500,
    color_sequence: Optional[str] = None,
) -> go.Figure:
    """Generate an interactive line plot."""
    labels = {}
    if x_label:
        labels[x_col] = x_label
    if y_label:
        labels[y_col] = y_label

    fig = px.line(
        df,
        x=x_col,
        y=y_col,
        color=color_col if color_col and color_col != "None" else None,
        title=title or f"{y_col} vs {x_col}",
        labels=labels,
        color_discrete_sequence=getattr(px.colors.qualitative, color_sequence, None)
        if color_sequence
        else None,
    )
    fig.update_layout(height=height, template="plotly_white")
    return fig


def create_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: Optional[str] = None,
    color_col: Optional[str] = None,
    barmode: str = "group",
    orientation: str = "v",
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    height: int = 500,
    color_sequence: Optional[str] = None,
) -> go.Figure:
    """Generate an interactive bar chart (counts or aggregated values)."""
    labels = {}
    if x_label:
        labels[x_col] = x_label
    if y_col and y_label:
        labels[y_col] = y_label

    color = color_col if color_col and color_col != "None" else None

    # If y_col is omitted, compute category counts
    if not y_col or y_col == "None":
        counts = df[x_col].value_counts().reset_index()
        counts.columns = [x_col, "Count"]
        fig = px.bar(
            counts,
            x=x_col if orientation == "v" else "Count",
            y="Count" if orientation == "v" else x_col,
            title=title or f"Frequency of {x_col}",
            orientation=orientation,
            color_discrete_sequence=getattr(px.colors.qualitative, color_sequence, None)
            if color_sequence
            else None,
        )
    else:
        fig = px.bar(
            df,
            x=x_col if orientation == "v" else y_col,
            y=y_col if orientation == "v" else x_col,
            color=color,
            barmode=barmode,
            title=title or f"{y_col} by {x_col}",
            labels=labels,
            orientation=orientation,
            color_discrete_sequence=getattr(px.colors.qualitative, color_sequence, None)
            if color_sequence
            else None,
        )
    fig.update_layout(height=height, template="plotly_white")
    return fig


def create_scatter_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    size_col: Optional[str] = None,
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    height: int = 500,
    color_sequence: Optional[str] = None,
) -> go.Figure:
    """Generate an interactive scatter plot with optional color and size dimensions."""
    labels = {}
    if x_label:
        labels[x_col] = x_label
    if y_label:
        labels[y_col] = y_label

    color = color_col if color_col and color_col != "None" else None
    size = size_col if size_col and size_col != "None" else None

    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color=color,
        size=size,
        title=title or f"{y_col} vs {x_col}",
        labels=labels,
        color_discrete_sequence=getattr(px.colors.qualitative, color_sequence, None)
        if color_sequence
        else None,
    )
    fig.update_layout(height=height, template="plotly_white")
    return fig


def create_histogram(
    df: pd.DataFrame,
    x_col: str,
    nbins: int = 30,
    color_col: Optional[str] = None,
    marginal: Optional[str] = "box",
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    height: int = 500,
    color_sequence: Optional[str] = None,
) -> go.Figure:
    """Generate an interactive histogram with optional marginal box/rug."""
    labels = {}
    if x_label:
        labels[x_col] = x_label
    if y_label:
        labels["count"] = y_label

    color = color_col if color_col and color_col != "None" else None
    marginal_val = marginal if marginal and marginal != "None" else None

    fig = px.histogram(
        df,
        x=x_col,
        nbins=nbins,
        color=color,
        marginal=marginal_val,
        title=title or f"Distribution of {x_col}",
        labels=labels,
        color_discrete_sequence=getattr(px.colors.qualitative, color_sequence, None)
        if color_sequence
        else None,
    )
    fig.update_layout(bargap=0.08, height=height, template="plotly_white")
    return fig


def create_box_plot(
    df: pd.DataFrame,
    y_col: str,
    x_col: Optional[str] = None,
    color_col: Optional[str] = None,
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    height: int = 500,
    color_sequence: Optional[str] = None,
) -> go.Figure:
    """Generate an interactive box plot."""
    labels = {}
    if x_col and x_label:
        labels[x_col] = x_label
    if y_label:
        labels[y_col] = y_label

    x = x_col if x_col and x_col != "None" else None
    color = color_col if color_col and color_col != "None" else None

    fig = px.box(
        df,
        x=x,
        y=y_col,
        color=color,
        title=title or (f"Box Plot of {y_col} grouped by {x}" if x else f"Box Plot of {y_col}"),
        labels=labels,
        color_discrete_sequence=getattr(px.colors.qualitative, color_sequence, None)
        if color_sequence
        else None,
    )
    fig.update_layout(height=height, template="plotly_white")
    return fig


def create_pie_chart(
    df: pd.DataFrame,
    names_col: str,
    values_col: Optional[str] = None,
    hole: float = 0.0,
    title: Optional[str] = None,
    height: int = 500,
) -> go.Figure:
    """Generate an interactive pie or donut chart."""
    values = values_col if values_col and values_col != "None" else None

    if not values:
        counts = df[names_col].value_counts().reset_index()
        counts.columns = [names_col, "Count"]
        fig = px.pie(
            counts,
            names=names_col,
            values="Count",
            hole=hole,
            title=title or f"Composition of {names_col}",
        )
    else:
        fig = px.pie(
            df,
            names=names_col,
            values=values,
            hole=hole,
            title=title or f"{values_col} by {names_col}",
        )
    fig.update_layout(height=height, template="plotly_white")
    return fig


def create_heatmap(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "pearson",
    title: Optional[str] = None,
    height: int = 500,
) -> go.Figure:
    """Generate a correlation heatmap."""
    num_df = df.select_dtypes(include=[np.number])
    if columns:
        selected = [c for c in columns if c in num_df.columns]
        if len(selected) >= 2:
            num_df = num_df[selected]

    if num_df.shape[1] < 2:
        fig = go.Figure()
        fig.add_annotation(
            text="Heatmap requires at least two numerical columns.",
            showarrow=False,
            font=dict(size=14, color="#6B7280"),
        )
        return fig

    corr = num_df.corr(method=method).round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        title=title or f"{method.capitalize()} Correlation Heatmap",
    )
    fig.update_layout(height=height, template="plotly_white")
    return fig


def create_pair_plot(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    color_col: Optional[str] = None,
    title: Optional[str] = None,
    height: int = 650,
) -> go.Figure:
    """Generate an interactive pair plot / scatter matrix."""
    num_df = df.select_dtypes(include=[np.number])
    if columns:
        valid_cols = [c for c in columns if c in num_df.columns]
    else:
        # Default to first 4 numerical columns for performance
        valid_cols = num_df.columns[:4].tolist()

    if len(valid_cols) < 2:
        fig = go.Figure()
        fig.add_annotation(
            text="Pair plot requires at least two numerical columns.",
            showarrow=False,
            font=dict(size=14, color="#6B7280"),
        )
        return fig

    color = color_col if color_col and color_col != "None" else None

    fig = px.scatter_matrix(
        df,
        dimensions=valid_cols,
        color=color,
        title=title or "Pair Plot (Scatter Matrix)",
    )
    fig.update_layout(height=height, template="plotly_white")
    return fig
