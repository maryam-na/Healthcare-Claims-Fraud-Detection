"""Preprocessing and table joining for healthcare claims data."""

from __future__ import annotations

import logging
from typing import Dict

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


LOGGER = logging.getLogger(__name__)

DATE_COLUMNS = [
    "ClaimStartDt",
    "ClaimEndDt",
    "AdmissionDt",
    "DischargeDt",
    "DOB",
    "DOD",
]


def normalize_columns(df: DataFrame) -> DataFrame:
    """Trim whitespace from string columns and keep original Kaggle column names."""
    for field in df.schema.fields:
        if field.dataType.simpleString() == "string":
            df = df.withColumn(field.name, F.trim(F.col(field.name)))
    return df


def cast_dates(df: DataFrame) -> DataFrame:
    """Convert known date columns when present."""
    for column in DATE_COLUMNS:
        if column in df.columns:
            df = df.withColumn(column, F.to_date(F.col(column), "yyyy-MM-dd"))
    return df


def clean_claims(df: DataFrame, claim_type: str) -> DataFrame:
    """Clean a claim-level table and add a source flag."""
    return (
        cast_dates(normalize_columns(df))
        .dropDuplicates(["ClaimID"])
        .withColumn("claim_type", F.lit(claim_type))
    )


def preprocess_tables(frames: Dict[str, DataFrame]) -> DataFrame:
    """Join inpatient, outpatient, beneficiary, and provider label tables."""
    LOGGER.info("Preprocessing claims and joining source tables")

    labels = normalize_columns(frames["labels"]).dropDuplicates(["Provider"])
    labels = labels.withColumn(
        "label", F.when(F.upper(F.col("PotentialFraud")) == "YES", F.lit(1.0)).otherwise(F.lit(0.0))
    )

    beneficiary = cast_dates(normalize_columns(frames["beneficiary"])).dropDuplicates(["BeneID"])

    inpatient = clean_claims(frames["inpatient"], "inpatient")
    outpatient = clean_claims(frames["outpatient"], "outpatient")
    common_columns = sorted(set(inpatient.columns).intersection(outpatient.columns))
    claims = inpatient.select(common_columns).unionByName(outpatient.select(common_columns))

    claims = claims.join(beneficiary, on="BeneID", how="left").join(labels, on="Provider", how="inner")

    numeric_defaults = {
        "InscClaimAmtReimbursed": 0.0,
        "DeductibleAmtPaid": 0.0,
        "IPAnnualReimbursementAmt": 0.0,
        "IPAnnualDeductibleAmt": 0.0,
        "OPAnnualReimbursementAmt": 0.0,
        "OPAnnualDeductibleAmt": 0.0,
    }
    fillable = {key: value for key, value in numeric_defaults.items() if key in claims.columns}
    return claims.fillna(fillable)
