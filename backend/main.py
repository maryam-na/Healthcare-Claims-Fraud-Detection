"""Executable PySpark pipeline for healthcare provider fraud detection."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from anomaly_detection import add_anomaly_scores
from evaluate import write_all_evaluation_artifacts
from feature_engineering import build_provider_features
from ingest import create_spark_session, load_raw_data
from preprocessing import preprocess_tables
from risk_scoring import add_risk_scores, write_top_suspicious
from train_model import extract_feature_importance, train_random_forest


ROOT_DIR = Path(__file__).resolve().parents[1]


def configure_logging() -> None:
    """Configure consistent pipeline logs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run the healthcare fraud ML pipeline.")
    parser.add_argument("--raw-dir", default=str(ROOT_DIR / "data" / "raw"))
    parser.add_argument("--processed-dir", default=str(ROOT_DIR / "data" / "processed"))
    parser.add_argument("--outputs-dir", default=str(ROOT_DIR / "outputs"))
    parser.add_argument("--models-dir", default=str(ROOT_DIR / "models"))
    return parser.parse_args()


def main() -> None:
    """Run the complete backend pipeline before launching Streamlit."""
    configure_logging()
    args = parse_args()

    Path(args.processed_dir).mkdir(parents=True, exist_ok=True)
    Path(args.outputs_dir).mkdir(parents=True, exist_ok=True)
    Path(args.models_dir).mkdir(parents=True, exist_ok=True)

    spark = create_spark_session()
    try:
        raw_frames = load_raw_data(spark, args.raw_dir)
        claims = preprocess_tables(raw_frames)
        provider_features = build_provider_features(claims)
        provider_features.write.mode("overwrite").parquet(str(Path(args.processed_dir) / "provider_features"))

        training = train_random_forest(provider_features, args.models_dir)
        full_predictions = training.model.transform(provider_features)
        anomalies = add_anomaly_scores(provider_features, args.models_dir)
        risk_scored = add_risk_scores(full_predictions, anomalies)

        write_top_suspicious(risk_scored, args.outputs_dir)
        write_all_evaluation_artifacts(
            training.predictions,
            risk_scored,
            extract_feature_importance(training.model, training.feature_columns),
            args.outputs_dir,
        )
        logging.getLogger(__name__).info("Pipeline finished successfully")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
