"""Data ingestion utilities for the fraud detection pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


LOGGER = logging.getLogger(__name__)

RAW_FILES = {
    "labels": "Train.csv",
    "inpatient": "Train_Inpatientdata.csv",
    "outpatient": "Train_Outpatientdata.csv",
    "beneficiary": "Train_Beneficiarydata.csv",
}


def create_spark_session(app_name: str = "HealthcareFraudDetection") -> SparkSession:
    """Create a local Spark session for development runs."""
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )


def load_raw_data(spark: SparkSession, raw_dir: str | Path) -> Dict[str, DataFrame]:
    """Load Kaggle raw CSV files into Spark DataFrames."""
    raw_path = Path(raw_dir)
    frames: Dict[str, DataFrame] = {}

    for name, filename in RAW_FILES.items():
        file_path = raw_path / filename
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing {file_path}. Download the Kaggle dataset and place all CSVs in data/raw/."
            )

        LOGGER.info("Loading %s from %s", name, file_path)
        df = (
            spark.read.option("header", True)
            .option("inferSchema", True)
            .csv(str(file_path))
        )
        frames[name] = df.select([F.col(column).cast("string").alias(column) for column in df.columns])

    return frames
