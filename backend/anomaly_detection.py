"""Unsupervised anomaly detection with Spark KMeans distances."""

from __future__ import annotations

import logging
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from feature_engineering import FEATURE_COLUMNS


LOGGER = logging.getLogger(__name__)


def add_anomaly_scores(provider_features: DataFrame, model_dir: str | Path) -> DataFrame:
    """Cluster providers and score outliers by distance from assigned centroid."""
    LOGGER.info("Training KMeans anomaly model")
    assembler = VectorAssembler(inputCols=FEATURE_COLUMNS, outputCol="anomaly_features_raw", handleInvalid="keep")
    scaler = StandardScaler(
        inputCol="anomaly_features_raw",
        outputCol="anomaly_features",
        withStd=True,
        withMean=True,
    )
    kmeans = KMeans(featuresCol="anomaly_features", predictionCol="cluster", k=5, seed=42)
    pipeline = Pipeline(stages=[assembler, scaler, kmeans])
    model = pipeline.fit(provider_features)
    clustered = model.transform(provider_features)

    centers = model.stages[-1].clusterCenters()
    centers_broadcast = provider_features.sparkSession.sparkContext.broadcast(
        [center.tolist() for center in centers]
    )

    def distance_to_center(cluster: int, vector: object) -> float:
        values = vector.toArray().tolist()
        center = centers_broadcast.value[int(cluster)]
        return float(sum((value - center[idx]) ** 2 for idx, value in enumerate(values)) ** 0.5)

    distance_udf = F.udf(distance_to_center, DoubleType())
    scored = clustered.withColumn(
        "anomaly_distance", distance_udf(F.col("cluster"), F.col("anomaly_features"))
    )

    stats = scored.agg(
        F.min("anomaly_distance").alias("min_distance"),
        F.max("anomaly_distance").alias("max_distance"),
    ).first()
    min_distance = float(stats["min_distance"] or 0.0)
    max_distance = float(stats["max_distance"] or 1.0)
    denom = max(max_distance - min_distance, 1e-9)

    model.write().overwrite().save(str(Path(model_dir) / "kmeans_provider_anomaly"))
    return scored.withColumn(
        "anomaly_score", (F.col("anomaly_distance") - F.lit(min_distance)) / F.lit(denom)
    ).select("Provider", "anomaly_score", "anomaly_distance", "cluster")
