"""Model evaluation and output artifact generation."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)


LOGGER = logging.getLogger(__name__)


def _collect_predictions(predictions: DataFrame) -> pd.DataFrame:
    return predictions.withColumn("fraud_probability", vector_to_array("probability")[1]).select(
        "Provider",
        "label",
        "prediction",
        "fraud_probability",
    ).toPandas()


def evaluate_predictions(predictions: DataFrame, risk_scored: DataFrame, outputs_dir: str | Path) -> pd.DataFrame:
    """Compute core ML and business metrics, then write metrics.csv."""
    output_path = Path(outputs_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    auc_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    weighted_precision = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="weightedPrecision"
    )
    weighted_recall = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="weightedRecall"
    )
    f1_eval = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="f1"
    )

    prediction_pdf = _collect_predictions(predictions)
    fraud_precision, fraud_recall, fraud_f1, _ = precision_recall_fscore_support(
        prediction_pdf["label"],
        prediction_pdf["prediction"],
        labels=[1.0],
        zero_division=0,
    )
    pr_auc = average_precision_score(prediction_pdf["label"], prediction_pdf["fraud_probability"])

    total = risk_scored.count()
    top_k = max(int(total * 0.01), 1)
    full_fraud_count = risk_scored.filter(F.col("label") == 1.0).count()
    top_risk = risk_scored.orderBy(F.desc("risk_score")).limit(top_k)
    top_fraud_count = top_risk.filter(F.col("label") == 1.0).count()
    precision_at_k = top_fraud_count / top_k
    recall_at_k = top_fraud_count / max(full_fraud_count, 1)
    full_fraud_prevalence = full_fraud_count / max(total, 1)
    test_fraud_prevalence = float(prediction_pdf["label"].mean())
    lift_at_k = precision_at_k / max(full_fraud_prevalence, 1e-9)
    high_risk_claim_amount = (
        top_risk.agg(F.avg("avg_claim_amount")).first()[0] or 0.0
    )
    overall_claim_amount = risk_scored.agg(F.avg("avg_claim_amount")).first()[0] or 0.0
    anomaly_fraud_alignment = risk_scored.agg(F.corr("anomaly_score", "label")).first()[0] or 0.0

    rows = [
        {"metric": "roc_auc", "value": float(auc_eval.evaluate(predictions))},
        {"metric": "precision", "value": float(weighted_precision.evaluate(predictions))},
        {"metric": "recall", "value": float(weighted_recall.evaluate(predictions))},
        {"metric": "f1", "value": float(f1_eval.evaluate(predictions))},
        {"metric": "pr_auc", "value": float(pr_auc)},
        {"metric": "fraud_precision", "value": float(fraud_precision[0])},
        {"metric": "fraud_recall", "value": float(fraud_recall[0])},
        {"metric": "fraud_f1", "value": float(fraud_f1[0])},
        {"metric": "precision_at_top_1_percent", "value": float(precision_at_k)},
        {"metric": "recall_at_top_1_percent", "value": float(recall_at_k)},
        {"metric": "lift_at_top_1_percent", "value": float(lift_at_k)},
        {"metric": "full_fraud_prevalence", "value": float(full_fraud_prevalence)},
        {"metric": "test_fraud_prevalence", "value": float(test_fraud_prevalence)},
        {"metric": "top_1_percent_avg_claim_amount", "value": float(high_risk_claim_amount)},
        {"metric": "overall_avg_claim_amount", "value": float(overall_claim_amount)},
        {"metric": "anomaly_fraud_correlation", "value": float(anomaly_fraud_alignment)},
    ]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_path / "metrics.csv", index=False)
    return metrics


def plot_roc_curve(predictions: DataFrame, outputs_dir: str | Path) -> None:
    """Write ROC curve PNG."""
    pdf = _collect_predictions(predictions)
    fpr, tpr, _ = roc_curve(pdf["label"], pdf["fraud_probability"])
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}", color="#2563eb", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="#64748b")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Provider Fraud Classifier ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(Path(outputs_dir) / "roc_curve.png", dpi=160)
    plt.close()


def plot_confusion_matrix(predictions: DataFrame, outputs_dir: str | Path) -> None:
    """Write confusion matrix PNG."""
    pdf = _collect_predictions(predictions)
    matrix = confusion_matrix(pdf["label"], pdf["prediction"], labels=[0.0, 1.0])

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Fraud", "Fraud"],
        yticklabels=["Not Fraud", "Fraud"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(Path(outputs_dir) / "confusion_matrix.png", dpi=160)
    plt.close()


def plot_feature_importance(importances: list[tuple[str, float]], outputs_dir: str | Path) -> None:
    """Write feature importance PNG."""
    pdf = pd.DataFrame(importances[:15], columns=["feature", "importance"])
    plt.figure(figsize=(9, 6))
    sns.barplot(data=pdf, x="importance", y="feature", color="#0f766e")
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(Path(outputs_dir) / "feature_importance.png", dpi=160)
    plt.close()


def write_all_evaluation_artifacts(
    predictions: DataFrame,
    risk_scored: DataFrame,
    importances: list[tuple[str, float]],
    outputs_dir: str | Path,
) -> None:
    """Generate every metrics and validation artifact required by the dashboard."""
    LOGGER.info("Writing evaluation artifacts")
    evaluate_predictions(predictions, risk_scored, outputs_dir)
    plot_roc_curve(predictions, outputs_dir)
    plot_confusion_matrix(predictions, outputs_dir)
    plot_feature_importance(importances, outputs_dir)
