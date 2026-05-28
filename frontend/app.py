"""Streamlit dashboard entry point for healthcare fraud detection outputs."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from views.common import OUTPUTS_DIR, configure_page, load_metrics, load_provider_scores, render_missing_outputs
from views.metrics import render_metrics_page
from views.overview import render_overview_page
from views.risk_analysis import render_risk_analysis_page


ROOT_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    """Render dashboard navigation and selected page."""
    configure_page()
    scores = load_provider_scores()
    metrics = load_metrics()

    st.sidebar.title("Fraud Platform")
    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Model Metrics", "Risk Analysis"],
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    st.sidebar.caption("Backend artifacts")
    st.sidebar.code(str(OUTPUTS_DIR), language="text")

    if scores.empty:
        render_missing_outputs()
        return

    if page == "Overview":
        render_overview_page(scores)
    elif page == "Model Metrics":
        render_metrics_page(metrics, OUTPUTS_DIR)
    else:
        render_risk_analysis_page(scores)


if __name__ == "__main__":
    main()
