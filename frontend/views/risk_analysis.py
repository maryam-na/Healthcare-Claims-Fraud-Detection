"""Risk analysis dashboard view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from views.common import RISK_BUCKET_ORDER, add_risk_buckets


def render_risk_analysis_page(scores: pd.DataFrame) -> None:
    """Render threshold exploration and provider-level risk analysis."""
    scores = add_risk_buckets(scores)
    st.title("Risk Analysis")
    st.caption("Explore providers by risk bucket, score threshold, and known label.")

    control_col, summary_col = st.columns([1, 3])
    with control_col:
        bucket_filter = st.multiselect(
            "Risk buckets",
            RISK_BUCKET_ORDER,
            default=["High", "Critical"],
        )
        threshold = st.slider("Minimum risk score", 0.0, 1.0, 0.50, 0.01)
        fraud_only = st.checkbox("Known fraud labels only", value=False)

    filtered = scores[
        (scores["risk_score"] >= threshold) & (scores["risk_bucket"].isin(bucket_filter))
    ].copy()
    if fraud_only and "label" in filtered.columns:
        filtered = filtered[filtered["label"] == 1.0]

    with summary_col:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Selected Providers", f"{len(filtered):,}")
        col2.metric("Known Fraud Rate", f"{filtered['label'].mean() if not filtered.empty else 0:.1%}")
        col3.metric("Avg Claims", f"{filtered['total_claims'].mean() if not filtered.empty else 0:.1f}")
        col4.metric(
            "Avg Reimbursement",
            f"${filtered['total_reimbursement'].mean() if not filtered.empty else 0:,.0f}",
        )

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Risk Score Distribution")
        histogram = scores[["risk_score"]].sort_values("risk_score", ascending=False).reset_index(drop=True)
        st.area_chart(histogram)

    with right:
        st.subheader("Financial Outliers")
        plot_data = filtered if not filtered.empty else scores.sort_values("risk_score", ascending=False).head(100)
        st.scatter_chart(
            plot_data,
            x="total_reimbursement",
            y="risk_score",
            size="total_claims",
            color="PotentialFraud",
        )

    st.subheader("Provider Risk Table")
    columns = [
        "Provider",
        "PotentialFraud",
        "risk_bucket",
        "risk_score",
        "fraud_probability",
        "anomaly_score",
        "claim_deviation_score",
        "total_claims",
        "total_reimbursement",
        "avg_claim_amount",
        "unique_patients",
    ]
    st.dataframe(
        filtered.sort_values("risk_score", ascending=False)[columns],
        hide_index=True,
        use_container_width=True,
        column_config={
            "risk_bucket": "Bucket",
            "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1),
            "total_reimbursement": st.column_config.NumberColumn("Total Reimbursement", format="$%.2f"),
            "avg_claim_amount": st.column_config.NumberColumn("Avg Claim", format="$%.2f"),
        },
    )
