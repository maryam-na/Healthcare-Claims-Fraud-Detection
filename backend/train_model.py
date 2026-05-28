"""Supervised Spark ML training for provider fraud classification."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassificationModel, RandomForestClassifier
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.pipeline import PipelineModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from feature_engineering import FEATURE_COLUMNS


LOGGER = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Container for trained supervised model artifacts."""

    model: PipelineModel
    predictions: DataFrame
    train_data: DataFrame
    test_data: DataFrame
    feature_columns: list[str]


def add_class_weights(df: DataFrame) -> DataFrame:
    """Add inverse-frequency class weights for imbalanced provider labels."""
    counts = {row["label"]: row["count"] for row in df.groupBy("label").count().collect()}
    total = sum(counts.values())
    fraud_count = counts.get(1.0, 1)
    normal_count = counts.get(0.0, 1)
    fraud_weight = total / (2.0 * fraud_count)
    normal_weight = total / (2.0 * normal_count)
    return df.withColumn(
        "class_weight",
        F.when(F.col("label") == 1.0, F.lit(fraud_weight)).otherwise(F.lit(normal_weight)),
    )


def train_random_forest(provider_features: DataFrame, model_dir: str | Path) -> TrainingResult:
    """Train a weighted RandomForestClassifier using Spark MLlib."""
    LOGGER.info("Training weighted RandomForest classifier")
    weighted = add_class_weights(provider_features)
    train_data, test_data = weighted.randomSplit([0.8, 0.2], seed=42)

    assembler = VectorAssembler(inputCols=FEATURE_COLUMNS, outputCol="features_raw", handleInvalid="keep")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withStd=True, withMean=True)
    classifier = RandomForestClassifier(
        labelCol="label",
        featuresCol="features",
        weightCol="class_weight",
        probabilityCol="probability",
        predictionCol="prediction",
        numTrees=120,
        maxDepth=8,
        seed=42,
    )

    pipeline = Pipeline(stages=[assembler, scaler, classifier])
    model = pipeline.fit(train_data)
    predictions = model.transform(test_data)

    output_path = Path(model_dir) / "random_forest_provider_fraud"
    LOGGER.info("Saving model to %s", output_path)
    model.write().overwrite().save(str(output_path))

    return TrainingResult(
        model=model,
        predictions=predictions,
        train_data=train_data,
        test_data=test_data,
        feature_columns=FEATURE_COLUMNS,
    )


def extract_feature_importance(model: PipelineModel, feature_columns: list[str]) -> list[tuple[str, float]]:
    """Return sorted feature importances from the fitted RandomForest stage."""
    rf_model = next(
        stage for stage in model.stages if isinstance(stage, RandomForestClassificationModel)
    )
    pairs = zip(feature_columns, rf_model.featureImportances.toArray().tolist())
    return sorted(pairs, key=lambda item: item[1], reverse=True)
