# Healthcare Insurance Claims Fraud Detection Platform

An end-to-end, production-style ML engineering project for identifying high-risk healthcare insurance providers using PySpark, Spark MLlib, anomaly detection, provider-level risk scoring, and a Streamlit dashboard.

The project is built around the Kaggle **Healthcare Provider Fraud Detection Analysis** dataset. Fraud labels exist at the **provider level**, while the claim records are at the **claim level**, so the backend aggregates inpatient, outpatient, and beneficiary records into provider-level features before training.

## Highlights

- Distributed data processing with **PySpark**
- Provider-level feature engineering from claim-level data
- Weighted **Random Forest** supervised fraud classifier
- **KMeans** distance-based anomaly scoring
- Combined investigation risk score
- Backend-generated artifacts for dashboard visualization
- Streamlit dashboard with overview, model metrics, and risk exploration

## Dashboard

### Overview

![Dashboard overview](docs/assets/dashboard-overview.png)

### Model Metrics

![Model metrics](docs/assets/dashboard-metrics.png)

### Risk Analysis

![Risk analysis](docs/assets/dashboard-risk-analysis.png)

## Architecture

```mermaid
flowchart TD
    A["Raw Kaggle CSVs"] --> B["PySpark ingestion"]
    B --> C["Preprocessing + joins"]
    C --> D["Provider-level feature engineering"]
    D --> E["Weighted Random Forest"]
    D --> F["KMeans anomaly detection"]
    E --> G["Fraud probability"]
    F --> H["Anomaly score"]
    D --> I["Claim deviation score"]
    G --> J["Risk scoring"]
    H --> J
    I --> J
    J --> K["CSV + PNG artifacts"]
    K --> L["Streamlit dashboard"]
```

More detail is available in [docs/architecture.md](docs/architecture.md).

## Current Results

Latest local run on an 80/20 provider-level split:

| Metric | Value |
| --- | ---: |
| ROC-AUC | 0.924 |
| Weighted precision | 0.928 |
| Weighted recall | 0.912 |
| Weighted F1 | 0.918 |
| Precision@Top 1% risk | 1.000 |

These results should be described as strong ranking/classification performance, not “92% accuracy.” ROC-AUC measures how well the model ranks fraud providers above non-fraud providers across thresholds. Because fraud detection is imbalanced, the pipeline also reports PR-AUC, fraud-class precision/recall/F1, recall@K, lift@K, and fraud prevalence after running the backend.

## Dataset

Download the Kaggle dataset:

[Healthcare Provider Fraud Detection Analysis](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis)

Place these files in `data/raw/`:

```text
Train.csv
Train_Inpatientdata.csv
Train_Outpatientdata.csv
Train_Beneficiarydata.csv
```

The Kaggle test files are optional for this project. The backend uses the training files because they contain provider-level fraud labels and then creates its own 80/20 train-test split.

## Quick Start

PySpark requires Java. Eclipse Temurin JDK 17 works well:

```bash
java -version
```

Set up the project:

```bash
make install
```

Run the backend pipeline:

```bash
make pipeline
```

Launch the dashboard:

```bash
make dashboard
```

Equivalent manual commands:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python backend/main.py
streamlit run frontend/app.py
```

## Generated Artifacts

The backend generates local artifacts that are intentionally excluded from GitHub:

```text
outputs/metrics.csv
outputs/roc_curve.png
outputs/confusion_matrix.png
outputs/feature_importance.png
outputs/top_suspicious_providers.csv
outputs/all_provider_risk_scores.csv
models/random_forest_provider_fraud/
models/kmeans_provider_anomaly/
data/processed/provider_features/
```

`all_provider_risk_scores.csv` contains the full provider population. `top_suspicious_providers.csv` is the investigation queue sorted by risk score.

## Risk Score

The final provider score combines supervised fraud probability, unsupervised anomaly distance, and financial claim deviation:

```text
risk_score = 0.5 * fraud_probability
           + 0.3 * anomaly_score
           + 0.2 * claim_deviation_score
```

This score is designed for prioritizing investigation, not for proving fraud automatically.

## Project Structure

```text
.
├── backend/              # PySpark ingestion, features, modeling, evaluation
├── frontend/             # Streamlit dashboard
├── docs/                 # Architecture notes and dashboard screenshots
├── data/                 # Local raw/processed data, ignored by Git
├── models/               # Local Spark model artifacts, ignored by Git
├── outputs/              # Local generated CSV/PNG artifacts, ignored by Git
├── Makefile
├── requirements.txt
└── README.md
```

## Limitations

- The dataset is historical and simplified compared with a real claims platform.
- Labels are provider-level, so the system detects risky providers rather than individual fraudulent claims.
- Weighted metrics can look high in imbalanced classification; fraud-class metrics, PR-AUC, and top-K validation are included for a more honest view.
- A production deployment would need model monitoring, threshold governance, investigator feedback loops, privacy controls, and compliance review.
