"""Model metrics dashboard view."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


def _metric_value(metrics: pd.DataFrame, metric: str) -> float:
    match = metrics.loc[metrics["metric"] == metric, "value"]
    return float(match.iloc[0]) if not match.empty else 0.0


def render_metrics_page(metrics: pd.DataFrame, outputs_dir: Path) -> None:
    """Render classifier metrics, validation charts, and business checks."""
    st.title("Model Metrics")
    st.caption("Weighted metrics summarize the full test split; fraud-class metrics focus on the minority class.")

    if metrics.empty:
        st.info("No metrics file found. Run the backend pipeline first.")
        return

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("ROC-AUC", f"{_metric_value(metrics, 'roc_auc'):.3f}")
    col2.metric("PR-AUC", f"{_metric_value(metrics, 'pr_auc'):.3f}")
    col3.metric("Weighted F1", f"{_metric_value(metrics, 'f1'):.3f}")
    col4.metric("Fraud Recall", f"{_metric_value(metrics, 'fraud_recall'):.3f}")
    col5.metric("Lift@Top 1%", f"{_metric_value(metrics, 'lift_at_top_1_percent'):.1f}x")

    left, right = st.columns(2)
    with left:
        st.subheader("ROC Curve")
        roc_path = outputs_dir / "roc_curve.png"
        if roc_path.exists():
            st.image(str(roc_path), use_container_width=True)

    with right:
        st.subheader("Confusion Matrix")
        matrix_path = outputs_dir / "confusion_matrix.png"
        if matrix_path.exists():
            st.image(str(matrix_path), use_container_width=True)

    chart_col, image_col = st.columns([1, 1])
    with chart_col:
        st.subheader("Metric Summary")
        visible = metrics[
            metrics["metric"].isin(
                [
                    "roc_auc",
                    "pr_auc",
                    "precision",
                    "recall",
                    "f1",
                    "fraud_precision",
                    "fraud_recall",
                    "fraud_f1",
                ]
            )
        ]
        st.bar_chart(visible.set_index("metric")["value"])

        st.subheader("Business Validation")
        business_metrics = metrics[
            metrics["metric"].isin(
                [
                    "precision_at_top_1_percent",
                    "recall_at_top_1_percent",
                    "lift_at_top_1_percent",
                    "full_fraud_prevalence",
                    "test_fraud_prevalence",
                    "top_1_percent_avg_claim_amount",
                    "overall_avg_claim_amount",
                    "anomaly_fraud_correlation",
                ]
            )
        ]
        st.dataframe(business_metrics, hide_index=True, use_container_width=True)

    with image_col:
        st.subheader("Feature Importance")
        importance_path = outputs_dir / "feature_importance.png"
        if importance_path.exists():
            st.image(str(importance_path), use_container_width=True)
