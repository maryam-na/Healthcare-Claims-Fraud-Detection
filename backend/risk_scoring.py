"""Final provider risk scoring utilities."""

from __future__ import annotations

import logging
from pathlib import Path

from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


LOGGER = logging.getLogger(__name__)


def add_risk_scores(scored_predictions: DataFrame, anomalies: DataFrame) -> DataFrame:
    """Combine supervised probability, anomaly score, and claim deviation into risk score."""
    LOGGER.info("Building final risk scores")
    predictions = scored_predictions.withColumn("fraud_probability", vector_to_array("probability")[1])

    stats = predictions.agg(
        F.min("claim_amount_deviation").alias("min_deviation"),
        F.max("claim_amount_deviation").alias("max_deviation"),
    ).first()
    min_deviation = float(stats["min_deviation"] or 0.0)
    max_deviation = float(stats["max_deviation"] or 1.0)
    denom = max(max_deviation - min_deviation, 1e-9)

    predictions = predictions.withColumn(
        "claim_deviation_score",
        (F.col("claim_amount_deviation") - F.lit(min_deviation)) / F.lit(denom),
    )

    return (
        predictions.join(anomalies, on="Provider", how="left")
        .fillna({"anomaly_score": 0.0})
        .withColumn(
            "risk_score",
            0.5 * F.col("fraud_probability")
            + 0.3 * F.col("anomaly_score")
            + 0.2 * F.col("claim_deviation_score"),
        )
        .orderBy(F.desc("risk_score"))
    )


RISK_OUTPUT_COLUMNS = [
    "Provider",
    "PotentialFraud",
    "label",
    "fraud_probability",
    "anomaly_score",
    "claim_deviation_score",
    "risk_score",
    "total_claims",
    "avg_claim_amount",
    "total_reimbursement",
    "total_deductible",
    "unique_patients",
    "inpatient_claim_count",
    "outpatient_claim_count",
]


def write_risk_outputs(scored: DataFrame, outputs_dir: str | Path, limit: int = 100) -> None:
    """Write all provider scores and a top suspicious provider subset."""
    outputs_path = Path(outputs_dir)
    all_scores_path = outputs_path / "all_provider_risk_scores.csv"
    top_scores_path = outputs_path / "top_suspicious_providers.csv"

    LOGGER.info("Writing all provider risk scores to %s", all_scores_path)
    scored.select(RISK_OUTPUT_COLUMNS).toPandas().to_csv(all_scores_path, index=False)

    LOGGER.info("Writing top suspicious providers to %s", top_scores_path)
    scored.select(RISK_OUTPUT_COLUMNS).limit(limit).toPandas().to_csv(top_scores_path, index=False)


def write_top_suspicious(scored: DataFrame, outputs_dir: str | Path, limit: int = 100) -> None:
    """Write risk scoring outputs."""
    write_risk_outputs(scored, outputs_dir, limit)


def _legacy_write_top_suspicious(scored: DataFrame, outputs_dir: str | Path, limit: int = 100) -> None:
    """Legacy implementation retained for compatibility with older imports."""
    output_path = Path(outputs_dir) / "top_suspicious_providers.csv"
    columns = [
        "Provider",
        "PotentialFraud",
        "label",
        "fraud_probability",
        "anomaly_score",
        "claim_deviation_score",
        "risk_score",
        "total_claims",
        "avg_claim_amount",
        "total_reimbursement",
        "total_deductible",
        "unique_patients",
        "inpatient_claim_count",
        "outpatient_claim_count",
    ]
    LOGGER.info("Writing top suspicious providers to %s", output_path)
    scored.select(columns).limit(limit).toPandas().to_csv(output_path, index=False)
