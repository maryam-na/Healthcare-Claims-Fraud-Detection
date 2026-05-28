"""Streamlit page wrapper for model metrics."""

from __future__ import annotations

import sys
from pathlib import Path


FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from views.common import OUTPUTS_DIR, configure_page, load_metrics
from views.metrics import render_metrics_page


configure_page("Model Metrics")
render_metrics_page(load_metrics(), OUTPUTS_DIR)
