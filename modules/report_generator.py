"""Automated HTML Report Generator Module for Smart CSV Analyzer.

Synthesizes structural metadata, data quality metrics, statistical profiles,
outlier diagnostics, correlation insights, cleaning audit trails, and ML summaries
into a modern, responsive, self-contained HTML report.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from modules.eda import (
    detect_duplicates,
    detect_outliers_iqr,
    get_correlation_matrix,
    get_missing_values_summary,
    get_statistical_summary,
)


def dataframe_to_html_table(df: pd.DataFrame, max_rows: int = 15) -> str:
    """Convert a DataFrame into a styled HTML table."""
    if df.empty:
        return "<p class='empty-text'>No data available.</p>"
    preview = df.head(max_rows)
    return preview.to_html(
        classes="styled-table",
        index=True if preview.index.name or not isinstance(preview.index, pd.RangeIndex) else False,
        border=0,
    )


def generate_html_report(
    df: pd.DataFrame,
    filename: str,
    metadata: Dict[str, Any],
    cleaning_history: Optional[List[str]] = None,
    ml_results: Optional[Dict[str, Any]] = None,
    custom_title: Optional[str] = None,
) -> str:
    """Generate a self-contained, publication-ready HTML analysis report.

    Args:
        df: Input DataFrame.
        filename: Dataset filename.
        metadata: Dataset metadata dictionary.
        cleaning_history: List of audit trail messages from data cleaning.
        ml_results: Machine learning results dictionary (if trained).
        custom_title: Optional custom report title.

    Returns:
        Self-contained HTML report string.
    """
    now_str = datetime.now().strftime("%B %d, %Y - %H:%M:%S")
    report_title = custom_title or f"Executive Data Health & Analysis Report: {filename}"

    # Statistical profiles
    stat_summaries = get_statistical_summary(df)
    num_summary_html = dataframe_to_html_table(stat_summaries["numerical"])
    cat_summary_html = dataframe_to_html_table(stat_summaries["categorical"])

    # Missing & Duplicate Analysis
    missing_df = get_missing_values_summary(df)
    missing_table_html = dataframe_to_html_table(missing_df.head(15))
    dup_count, dup_pct, _ = detect_duplicates(df)

    # Outliers
    outlier_summary, _ = detect_outliers_iqr(df, factor=1.5)
    outlier_table_html = dataframe_to_html_table(outlier_summary.head(15))

    # Correlation Insights
    _, corr_pairs = get_correlation_matrix(df)
    corr_table_html = dataframe_to_html_table(corr_pairs.head(10))

    # Data Preview
    sample_data_html = dataframe_to_html_table(df.head(5))

    # Audit Trail HTML
    cleaning_items_html = ""
    if cleaning_history:
        cleaning_items_html = "<ul>" + "".join(f"<li>{item}</li>" for item in cleaning_history) + "</ul>"
    else:
        cleaning_items_html = "<p class='empty-text'>No cleaning operations recorded in this session.</p>"

    # Machine Learning Section HTML
    ml_section_html = ""
    if ml_results:
        m = ml_results["metrics"]
        metric_badges = ""
        for k, v in m.items():
            metric_badges += f"""
            <div class="kpi-card">
                <div class="kpi-value">{v}</div>
                <div class="kpi-label">{k}</div>
            </div>
            """
        ml_section_html = f"""
        <div class="section-card">
            <h2>🤖 Machine Learning Model Summary</h2>
            <p><strong>Model:</strong> {ml_results['model_name']} | <strong>Problem Type:</strong> {ml_results['problem_type'].capitalize()}</p>
            <p><strong>Target:</strong> <code>{ml_results['target_column']}</code> | <strong>Test Samples:</strong> {ml_results['test_samples']} (Trained on {ml_results['train_samples']})</p>
            <div class="kpi-grid">
                {metric_badges}
            </div>
        </div>
        """

    html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{report_title}</title>
    <style>
        :root {{
            --primary: #1E3A8A;
            --secondary: #3B82F6;
            --accent: #10B981;
            --bg: #F8FAFC;
            --card-bg: #FFFFFF;
            --text-main: #0F172A;
            --text-muted: #64748B;
            --border: #E2E8F0;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background-color: var(--bg);
            color: var(--text-main);
            margin: 0;
            padding: 2rem;
            line-height: 1.6;
        }}
        .container {{
            max-width: 1100px;
            margin: 0 auto;
        }}
        .header {{
            background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%);
            color: white;
            padding: 2.5rem;
            border-radius: 12px;
            margin-bottom: 2rem;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }}
        .header h1 {{
            margin: 0 0 0.5rem 0;
            font-size: 2.2rem;
        }}
        .header p {{
            margin: 0;
            opacity: 0.9;
            font-size: 1rem;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }}
        .kpi-card {{
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 1.25rem;
            text-align: center;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }}
        .kpi-value {{
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--primary);
        }}
        .kpi-label {{
            font-size: 0.85rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-top: 0.25rem;
        }}
        .section-card {{
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 2rem;
            margin-bottom: 2rem;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }}
        .section-card h2 {{
            color: var(--primary);
            margin-top: 0;
            font-size: 1.4rem;
            border-bottom: 2px solid var(--border);
            padding-bottom: 0.5rem;
        }}
        .section-card h3 {{
            color: var(--text-main);
            font-size: 1.1rem;
            margin-top: 1.5rem;
        }}
        .styled-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 1rem 0;
            font-size: 0.9rem;
        }}
        .styled-table th {{
            background-color: #F1F5F9;
            color: var(--text-main);
            text-align: left;
            padding: 10px 14px;
            font-weight: 600;
            border-bottom: 2px solid var(--border);
        }}
        .styled-table td {{
            padding: 8px 14px;
            border-bottom: 1px solid var(--border);
        }}
        .styled-table tr:nth-child(even) {{
            background-color: #F8FAFC;
        }}
        .styled-table tr:hover {{
            background-color: #EFF6FF;
        }}
        .badge {{
            display: inline-block;
            padding: 0.25rem 0.6rem;
            border-radius: 9999px;
            font-size: 0.8rem;
            font-weight: 600;
        }}
        .badge-success {{ background: #D1FAE5; color: #065F46; }}
        .badge-warning {{ background: #FEF3C7; color: #92400E; }}
        .empty-text {{ color: var(--text-muted); font-style: italic; }}
        .footer {{
            text-align: center;
            font-size: 0.85rem;
            color: var(--text-muted);
            margin-top: 3rem;
            padding-top: 1.5rem;
            border-top: 1px solid var(--border);
        }}
        @media print {{
            body {{ padding: 0; background: white; }}
            .section-card {{ box-shadow: none; border: 1px solid #ccc; page-break-inside: avoid; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <div class="header">
            <h1>📊 {report_title}</h1>
            <p>Dataset: <strong>{filename}</strong> | Generated on: {now_str} | Smart CSV Analyzer</p>
        </div>

        <!-- High-Level Overview KPIs -->
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-value">{metadata.get('total_rows', len(df)):,}</div>
                <div class="kpi-label">Total Rows</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{metadata.get('total_columns', len(df.columns))}</div>
                <div class="kpi-label">Total Columns</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{len(metadata.get('numerical_columns', []))}</div>
                <div class="kpi-label">Numerical Features</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{len(metadata.get('categorical_columns', []))}</div>
                <div class="kpi-label">Categorical Features</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{metadata.get('missing_cells', 0):,}</div>
                <div class="kpi-label">Missing Cells</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{dup_count:,}</div>
                <div class="kpi-label">Duplicate Rows</div>
            </div>
        </div>

        <!-- Data Sample Preview -->
        <div class="section-card">
            <h2>📋 Dataset Preview (First 5 Rows)</h2>
            {sample_data_html}
        </div>

        <!-- Data Quality & Missingness -->
        <div class="section-card">
            <h2>❓ Data Quality & Missing Value Diagnostics</h2>
            <p>Summary of missing elements across columns:</p>
            {missing_table_html}
        </div>

        <!-- Statistical Profiling -->
        <div class="section-card">
            <h2>📈 Statistical Summary</h2>
            <h3>Numerical Features</h3>
            {num_summary_html}
            <h3>Categorical Features</h3>
            {cat_summary_html}
        </div>

        <!-- Outliers -->
        <div class="section-card">
            <h2>🚨 Outlier Detection (Interquartile Range - 1.5x)</h2>
            <p>Features flagged with anomalous boundary deviations:</p>
            {outlier_table_html}
        </div>

        <!-- Correlations -->
        <div class="section-card">
            <h2>🔗 Correlation Insights (Top Relationships)</h2>
            <p>Highest pairwise linear associations identified among numerical attributes:</p>
            {corr_table_html}
        </div>

        <!-- Machine Learning (Conditional) -->
        {ml_section_html}

        <!-- Transformation Audit Trail -->
        <div class="section-card">
            <h2>🧹 Data Cleaning Audit Trail</h2>
            {cleaning_items_html}
        </div>

        <!-- Footer -->
        <div class="footer">
            <p>Generated automatically by <strong>Smart CSV Analyzer</strong> | Enterprise-grade Data Science & Analytics Platform</p>
        </div>
    </div>
</body>
</html>
"""
    return html_template
