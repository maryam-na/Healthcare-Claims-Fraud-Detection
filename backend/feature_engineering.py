"""Provider-level feature engineering with Spark aggregations and windows."""

from __future__ import annotations

import logging
from typing import List

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


LOGGER = logging.getLogger(__name__)

CHRONIC_COLUMNS = [
    "ChronicCond_Alzheimer",
    "ChronicCond_Heartfailure",
    "ChronicCond_KidneyDisease",
    "ChronicCond_Cancer",
    "ChronicCond_ObstrPulmonary",
    "ChronicCond_Depression",
    "ChronicCond_Diabetes",
    "ChronicCond_IschemicHeart",
    "ChronicCond_Osteoporasis",
    "ChronicCond_rheumatoidarthritis",
    "ChronicCond_stroke",
]

FEATURE_COLUMNS = [
    "total_claims",
    "avg_claim_amount",
    "total_reimbursement",
    "total_deductible",
    "inpatient_claim_count",
    "outpatient_claim_count",
    "unique_patients",
    "avg_days_between_claims",
    "claim_frequency_per_month",
    "max_rolling_30d_activity",
    "avg_age",
    "avg_chronic_condition_count",
    "avg_beneficiary_risk_proxy",
    "claim_amount_deviation",
    "reimbursement_ratio",
    "deductible_ratio",
]


def _safe_double(column: str) -> F.Column:
    """Parse numeric-looking values while tolerating Kaggle NA strings."""
    value = F.trim(F.col(column).cast("string"))
    return F.when(
        value.rlike(r"^-?\d+(\.\d+)?$"),
        value.cast("double"),
    ).otherwise(F.lit(None).cast("double"))


def _available_chronic_columns(df: DataFrame) -> List[str]:
    return [column for column in CHRONIC_COLUMNS if column in df.columns]


def add_claim_level_features(df: DataFrame) -> DataFrame:
    """Create claim-level helper columns used by provider-level aggregation."""
    chronic_columns = _available_chronic_columns(df)
    chronic_exprs = [
        F.when(F.trim(F.col(column).cast("string")) == "1", F.lit(1)).otherwise(F.lit(0))
        for column in chronic_columns
    ]
    chronic_count = sum(chronic_exprs, F.lit(0)) if chronic_exprs else F.lit(0)

    df = df.withColumn("claim_amount", F.coalesce(_safe_double("InscClaimAmtReimbursed"), F.lit(0.0)))
    df = df.withColumn("deductible_amount", F.coalesce(_safe_double("DeductibleAmtPaid"), F.lit(0.0)))
    df = df.withColumn("claim_month", F.trunc(F.col("ClaimStartDt"), "month"))
    df = df.withColumn("age", F.floor(F.datediff(F.col("ClaimStartDt"), F.col("DOB")) / F.lit(365.25)))
    df = df.withColumn("chronic_condition_count", chronic_count.cast("double"))
    df = df.withColumn(
        "beneficiary_risk_proxy",
        F.coalesce(F.col("age"), F.lit(0)) / F.lit(100.0)
        + F.col("chronic_condition_count") / F.lit(10.0),
    )

    provider_window = Window.partitionBy("Provider").orderBy("ClaimStartDt")
    df = df.withColumn(
        "days_between_claims",
        F.datediff(F.col("ClaimStartDt"), F.lag("ClaimStartDt").over(provider_window)),
    )

    rolling_window = (
        Window.partitionBy("Provider")
        .orderBy(F.col("ClaimStartDt").cast("timestamp").cast("long"))
        .rangeBetween(-30 * 24 * 60 * 60, 0)
    )
    return df.withColumn("rolling_30d_activity", F.count("*").over(rolling_window))


def build_provider_features(claims: DataFrame) -> DataFrame:
    """Aggregate claim-level data into one feature row per provider."""
    LOGGER.info("Engineering provider-level features")
    enriched = add_claim_level_features(claims)

    provider_features = enriched.groupBy("Provider").agg(
        F.count("*").cast("double").alias("total_claims"),
        F.avg("claim_amount").alias("avg_claim_amount"),
        F.sum("claim_amount").alias("total_reimbursement"),
        F.sum("deductible_amount").alias("total_deductible"),
        F.sum(F.when(F.col("claim_type") == "inpatient", 1).otherwise(0)).cast("double").alias(
            "inpatient_claim_count"
        ),
        F.sum(F.when(F.col("claim_type") == "outpatient", 1).otherwise(0)).cast("double").alias(
            "outpatient_claim_count"
        ),
        F.countDistinct("BeneID").cast("double").alias("unique_patients"),
        F.avg(F.coalesce(F.col("days_between_claims"), F.lit(0.0))).alias("avg_days_between_claims"),
        F.countDistinct("claim_month").cast("double").alias("active_months"),
        F.max("rolling_30d_activity").cast("double").alias("max_rolling_30d_activity"),
        F.avg("age").alias("avg_age"),
        F.avg("chronic_condition_count").alias("avg_chronic_condition_count"),
        F.avg("beneficiary_risk_proxy").alias("avg_beneficiary_risk_proxy"),
        F.first("label").alias("label"),
        F.first("PotentialFraud").alias("PotentialFraud"),
    )

    provider_features = provider_features.withColumn(
        "claim_frequency_per_month",
        F.col("total_claims") / F.when(F.col("active_months") == 0, F.lit(1.0)).otherwise(F.col("active_months")),
    )

    global_stats = provider_features.agg(
        F.avg("avg_claim_amount").alias("global_avg_claim"),
        F.stddev("avg_claim_amount").alias("global_std_claim"),
    ).first()
    global_avg = float(global_stats["global_avg_claim"] or 0.0)
    global_std = float(global_stats["global_std_claim"] or 1.0)

    provider_features = provider_features.withColumn(
        "claim_amount_deviation",
        F.abs(F.col("avg_claim_amount") - F.lit(global_avg)) / F.lit(global_std or 1.0),
    )
    provider_features = provider_features.withColumn(
        "reimbursement_ratio",
        F.col("total_reimbursement")
        / F.when(F.col("total_claims") == 0, F.lit(1.0)).otherwise(F.col("total_claims")),
    )
    provider_features = provider_features.withColumn(
        "deductible_ratio",
        F.col("total_deductible")
        / F.when(F.col("total_reimbursement") == 0, F.lit(1.0)).otherwise(F.col("total_reimbursement")),
    )

    return provider_features.fillna(0.0, subset=FEATURE_COLUMNS)
