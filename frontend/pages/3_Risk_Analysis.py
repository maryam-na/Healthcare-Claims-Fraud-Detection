"""Streamlit page wrapper for provider risk analysis."""

from __future__ import annotations

import sys
from pathlib import Path


FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from views.common import configure_page, load_provider_scores, render_missing_outputs
from views.risk_analysis import render_risk_analysis_page


configure_page("Risk Analysis")
scores = load_provider_scores()
if scores.empty:
    render_missing_outputs()
else:
    render_risk_analysis_page(scores)
