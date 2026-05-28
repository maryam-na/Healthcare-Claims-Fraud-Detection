"""Overview dashboard view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from views.common import RISK_BUCKET_ORDER, add_risk_buckets


def render_overview_page(scores: pd.DataFrame) -> None:
    """Render provider risk and investigation queue overview."""
    scores = add_risk_buckets(scores)
    st.title("Healthcare Insurance Claims Fraud Detection")
    st.caption("Provider-level fraud risk scoring from claim-level healthcare insurance records.")

    total_providers = scores["Provider"].nunique()
    average_risk = scores["risk_score"].mean()
    max_risk = scores["risk_score"].max()
    critical_count = int((scores["risk_bucket"] == "Critical").sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Providers", f"{total_providers:,}")
    col2.metric("Average Risk", f"{average_risk:.3f}")
    col3.metric("Max Risk", f"{max_risk:.3f}")
    col4.metric("Critical Risk", f"{critical_count:,}")

    dist_col, bucket_col = st.columns([1, 1])
    with dist_col:
        st.subheader("Fraud Label Distribution")
        fraud_counts = scores["PotentialFraud"].value_counts().rename_axis("label").reset_index(name="providers")
        st.bar_chart(fraud_counts, x="label", y="providers")

    with bucket_col:
        st.subheader("Risk Bucket Distribution")
        bucket_counts = (
            scores["risk_bucket"]
            .value_counts()
            .reindex(RISK_BUCKET_ORDER, fill_value=0)
            .rename_axis("bucket")
            .reset_index(name="providers")
        )
        st.bar_chart(bucket_counts, x="bucket", y="providers")

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Investigation Queue")
        display_columns = [
            "Provider",
            "PotentialFraud",
            "risk_bucket",
            "risk_score",
            "fraud_probability",
            "anomaly_score",
            "total_claims",
            "avg_claim_amount",
            "unique_patients",
        ]
        st.dataframe(
            scores.sort_values("risk_score", ascending=False).head(100)[display_columns],
            hide_index=True,
            use_container_width=True,
            column_config={
                "risk_bucket": "Bucket",
                "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1),
                "fraud_probability": st.column_config.NumberColumn("Fraud Probability", format="%.3f"),
                "anomaly_score": st.column_config.NumberColumn("Anomaly", format="%.3f"),
                "avg_claim_amount": st.column_config.NumberColumn("Avg Claim", format="$%.2f"),
            },
        )

    with right:
        st.subheader("Risk Composition")
        top = scores.sort_values("risk_score", ascending=False).head(10).set_index("Provider")
        st.bar_chart(top[["fraud_probability", "anomaly_score", "claim_deviation_score"]])

        st.subheader("Claim Profile")
        st.scatter_chart(
            scores,
            x="avg_claim_amount",
            y="risk_score",
            size="total_claims",
            color="PotentialFraud",
        )
