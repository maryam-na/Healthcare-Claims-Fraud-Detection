"""Streamlit page wrapper for the overview dashboard."""

from __future__ import annotations

import sys
from pathlib import Path


FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from views.common import configure_page, load_provider_scores, render_missing_outputs
from views.overview import render_overview_page


configure_page("Overview")
scores = load_provider_scores()
if scores.empty:
    render_missing_outputs()
else:
    render_overview_page(scores)
