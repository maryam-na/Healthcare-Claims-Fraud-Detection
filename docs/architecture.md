# Architecture

```mermaid
flowchart TD
    A["Kaggle raw CSV files"] --> B["PySpark ingestion"]
    B --> C["Claims + beneficiary + provider-label joins"]
    C --> D["Provider-level feature engineering"]
    D --> E["Weighted Random Forest classifier"]
    D --> F["KMeans anomaly model"]
    E --> G["Fraud probability"]
    F --> H["Anomaly score"]
    D --> I["Claim deviation score"]
    G --> J["Provider risk score"]
    H --> J
    I --> J
    J --> K["CSV + PNG artifacts"]
    K --> L["Streamlit dashboard"]
```

The dataset provides fraud labels at provider level, while the raw claim data is at claim level. The backend therefore aggregates claims into provider-level behavior before training and scoring.

## Pipeline Stages

1. **Ingestion**: load provider labels, inpatient claims, outpatient claims, and beneficiary records.
2. **Preprocessing**: normalize schemas, parse dates, handle missing and `NA` values, join claims to beneficiaries and labels.
3. **Feature Engineering**: create provider-level claim volume, reimbursement, temporal, beneficiary risk, and financial anomaly features.
4. **Modeling**: train a weighted Random Forest classifier and a KMeans anomaly model.
5. **Risk Scoring**: combine fraud probability, anomaly score, and claim deviation into a final provider risk score.
6. **Dashboarding**: Streamlit reads generated files only; it does not train models.
