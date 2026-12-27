# Credit Risk Scoring & Governance Engine (RSGE)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Airflow](https://img.shields.io/badge/Apache%20Airflow-017CEE?style=for-the-badge&logo=apacheairflow&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

An end-to-end **Credit Risk Scoring & Governance Engine (RSGE)** featuring leakage-free `train/val/untouched-test` validation, isotonic probability calibration, asymmetric business-cost threshold optimization, algorithmic fairness auditing, PSI/KS drift monitoring, and real-time explainable scoring via Flask and Docker.

---

## End-to-End System Architecture

```mermaid
flowchart TD
    subgraph ETL["1. ETL Pipeline Layer (etl_pipeline/)"]
        A[Raw Data / Kaggle / Database] --> B[Task 1: Extract Client Data]
        B --> C[Task 2: Transform & Feature Engineering]
        C --> D[Task 3: Load Output CSV / PostgreSQL Table]
    end

    subgraph Train["2. ML Training & Governance Layer (src/RSGE/)"]
        D -->|Ingest ETL Dataset| E[Data Ingestion: Stratified 70/15/15 Split]
        E --> F[Data Transformation & Outlier Clipping]
        F --> G[Model Trainer & Isotonic Calibration]
        G --> H["Governance Auditor: Cost Threshold, Fairness & SHAP"]
        H --> I["Artifacts: model.pkl, explainer.pkl & metadata.json"]
    end

    subgraph Monitor["3. CI/CD & Drift Monitoring"]
        I --> J["GitHub Actions: Ruff, Bandit, Pytest & Quality Gates"]
        K["Airflow Drift DAG: 7-Day PSI/KS Audit"] --> L[(PostgreSQL: prediction_audit)]
    end

    subgraph Serve["4. Production Serving & Audit Logging"]
        I --> M["Dockerized Flask + Gunicorn API (app.py)"]
        M --> N["POST /api/v1/score | GET /health | GET /metrics"]
        M --> L
    end
```

---

## Key Features

- **Automated ETL Pipeline**: Orchestrated using **Apache Airflow DAGs** (TaskFlow API) and a **Standalone Python Runner** with automatic schema standardization, categorical mapping, and data cleaning.
- **Financial Feature Engineering**: Calculates credit utilization, debt-to-bill ratios, repayment delay metrics, bill trajectory trends, and age demographics.
- **Modular Machine Learning Pipeline**: Scikit-Learn pipeline handling imputation, robust outlier clipping, and scaling.
- **Multi-Model Comparison**: Evaluates Logistic Regression, Random Forest, and Gradient Boosting with automated hyperparameter tuning via GridSearchCV.
- **Experiment Tracking**: Integrated with MLflow and DagsHub for experiment tracking and model registration.
- **Interactive Web Application**: Flask web portal enabling interactive risk assessment on customer profiles.
- **Comprehensive Testing Suite**: Unit and integration tests covering data pipelines, preprocessors, inference logic, and Flask web endpoints.

---

## Financial Risk Features Engineered

| Feature Name | Description | Calculation Logic |
| :--- | :--- | :--- |
| `AVG_PAY_DELAY` | Mean repayment delay across past 6 months | `mean(PAY_0, PAY_2, ..., PAY_6)` |
| `MAX_PAY_DELAY` | Peak delinquency status reached | `max(PAY_0, PAY_2, ..., PAY_6)` |
| `NUM_MONTHS_DELAYED` | Total count of delinquent months | `sum(PAY_i > 0)` |
| `TOTAL_BILL_AMT` | Cumulative bill statement liability | `sum(BILL_AMT1 ... BILL_AMT6)` |
| `CREDIT_UTILIZATION` | Latest credit line utilization ratio | `BILL_AMT1 / (LIMIT_BAL + 1e-5)` |
| `BILL_TREND` | Net debt trajectory (Recent vs. Historical) | `BILL_AMT1 - BILL_AMT6` |
| `PAY_TO_BILL_RATIO` | Cumulative payment to bill ratio | `TOTAL_PAY_AMT / (TOTAL_BILL_AMT + 1e-5)` |
| `AGE_GROUP` | Demographic age category | Binned: `[20-30, 30-40, 40-50, 50-60, 60+]` |

---

## Model Performance & Evaluation Results

The models were trained and tuned using **3-fold Cross-Validation** with **GridSearchCV** on the 70% training split and benchmarked on the 15% validation split (**Validation ROC-AUC**):

| Model | Hyperparameter Search Space | Val ROC-AUC | Status |
| :--- | :--- | :--- | :--- |
| **Gradient Boosting** | `n_estimators: [100]`, `learning_rate: [0.08, 0.1]`, `max_depth: [4]` | **78.04%** (0.7804) | **Best Model (Selected & Calibrated)** |
| **Hist Gradient Boosting** | `max_iter: [100, 200]`, `learning_rate: [0.05, 0.1]`, `max_depth: [4, 6]` | **78.02%** (0.7802) | Runner-Up |
| **Random Forest** | `n_estimators: [150]`, `max_depth: [10, 20]`, `min_samples_leaf: [5, 10]` | **77.78%** (0.7778) | 3rd Place |
| **Logistic Regression** | `C: [0.1, 1.0, 5.0]`, `class_weight: 'balanced'`, `max_iter: 1000` | **75.44%** (0.7544) | Baseline |

*The winning **Gradient Boosting** classifier is wrapped in isotonic `CalibratedClassifierCV` on the validation split and serialized to `artifacts/model.pkl` (`artifacts/calibrated_model.pkl`), alongside `artifacts/preprocessor.pkl`, `artifacts/explainer.pkl`, and `artifacts/model_metadata.json`.*

---

## Getting Started & Execution Flow

### Prerequisites
- Python 3.8+ (recommended Python 3.10+)
- Git

### 1. Installation
```bash
# Clone the repository
git clone https://github.com/harshal3558/Credit-Risk-Scoring-Governance-Engine.git
cd Credit-Risk-Scoring-Governance-Engine

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate       # On Linux/macOS
# .\venv\Scripts\activate      # On Windows (PowerShell)

# Install dependencies
pip install -r requirements.txt
```

---

### 2. Running the Complete Pipeline

#### **Step 1: Execute the ETL Pipeline**
Extracts raw credit data, runs feature engineering, and writes the curated dataset:
```bash
python etl_pipeline/main.py
```
*Output:* Saves `etl_pipeline/include/transformed_credit_card_default.csv`.

*(Optional)* Run orchestrated via Apache Airflow:
```bash
cd etl_pipeline
docker compose up -d
```
Access the Airflow UI at `http://localhost:8080` (Username: `airflow`, Password: `airflow`).

---

#### **Step 2: Train the Machine Learning Model**
Ingests the ETL dataset, applies transformations, tunes models, and exports artifacts:
```bash
python main.py
```
*(Or invoke directly: `python -m src.RSGE.pipelines.training_pipeline`)*

*Outputs:*
* `artifacts/train.csv`, `artifacts/val.csv`, and `artifacts/test.csv` (stratified 70/15/15)
* `artifacts/preprocessor.pkl`, `artifacts/model.pkl`, `artifacts/calibrated_model.pkl`, and `artifacts/explainer.pkl`
* `artifacts/model_metadata.json`, `artifacts/governance_report.json`, and `artifacts/drift_report.json`

---

#### **Step 3: Run the Test Suite**
Validate inference logic, preprocessor transforms, API contracts, and drift detection:
```bash
# Run full pytest suite
python -m pytest tests/test_app.py tests/test_senior_ds_pipeline.py -v --tb=short

# Run standalone inference check
python tests/test_inference_and_app.py
```

---

## Production Benchmarks & Governance Metrics

| Metric / Governance Check | Observed Result | Notes |
| :--- | :--- | :--- |
| **Untouched Test ROC-AUC / PR-AUC** | **0.7788 / 0.5328** | Tuned Gradient Boosting on 4,500 holdout accounts (15% split) |
| **Isotonic Calibration (Brier Score)** | **0.13250 → 0.13022** | Fitted on disjoint `val_cal` half (Test Brier: `0.1350`) |
| **Optimal Business Cost Threshold ($\tau$)** | **0.19** (`5:1` FN/FP cost) | Tuned on disjoint `val_thresh` half; **25.15%** loss reduction (`0.7731 → 0.5787`) |
| **4/5ths Fairness Audit (`SEX` / `AGE_GROUP`)** | **0.8737 / 0.8701** | Both pass `[0.80, 1.25]` disparate impact rule |
| **Subgroup Calibration Gap (Max \|PD - Actual\|)** | **0.0216 (`SEX`) / 0.0206 (`AGE_GROUP`)** | Equal Opportunity Diff: `0.0210` (`SEX`), `0.0782` (`AGE_GROUP`) |
| **Simulated Drift Demo (`scripts/simulate_drift_demo.py`)** | **Alert Triggered (`True`)** | `AVG_PAY_DELAY` PSI=`4.0790`, `PAY_TO_BILL_RATIO` PSI=`0.8175`, `CREDIT_UTILIZATION` PSI=`0.5135` |
| **API Scoring Latency (`POST /api/v1/score`, $n=200$)** | **p50: 218.20 ms / p95: 397.88 ms / p99: 475.23 ms** | Cached artifacts + plot-free JSON explanation mode |
| **Automated Test Suite (`pytest`)** | **10/10 Passed (45% src coverage)** | Includes auth (`401`), validation (`400`), rate-limit (`429`), and approval gates |

### Subgroup Fairness & Calibration Breakdown (Untouched Test Set, $n=4,500$)

| Protected Group | Count | Actual Default | Positive Rate | TPR (Recall) | FPR | FNR | Mean Pred PD | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SEX: Female` | 2,734 | 20.04% | 32.55% | 66.61% | 24.02% | 33.39% | 0.2189 | 0.12189 |
| `SEX: Male` | 1,766 | 25.37% | 37.26% | 64.51% | 28.00% | 35.49% | 0.2321 | 0.15534 |
| `AGE_GROUP: Adult (>=30)` | 3,086 | 22.10% | 32.86% | 63.20% | 24.25% | 36.80% | 0.2155 | 0.13565 |
| `AGE_GROUP: Youth (<30)` | 1,414 | 22.21% | 37.77% | 71.02% | 28.27% | 28.98% | 0.2426 | 0.13364 |

---

## Security, Automated Retraining & Cloud Deployment

* **API Security & Rate Limiting:** Set `RSGE_API_KEY` to enforce `X-API-Key` / `Authorization: Bearer` authentication (`401 Unauthorized` on invalid keys), strict payload range validation (`400 Bad Request`), and per-IP sliding-window rate limiting via `RSGE_RATE_LIMIT_PER_MIN` (`429 Too Many Requests` with `Retry-After`).
* **Drift Simulation & Automated Retraining:** Run `python scripts/simulate_drift_demo.py` to test PSI/KS breach detection. In Airflow, `monitor_credit_drift.py` branches on `PSI >= 0.20` or `KS p < 0.01` and triggers `retrain_credit_risk_model.py`, which runs `ModelApprovalWorkflow` (`artifacts/model_approval.json`) before promoting a challenger model.
* **Cloud Infrastructure as Code (`infra/`):**
  * **AWS ECS Fargate + ECR:** `infra/aws-ecs/main.tf` (Terraform)
  * **Azure Container Apps:** `infra/azure/container-app.bicep` (Bicep)

---

#### **Step 4: Launch the Unified Production Stack (Docker Compose)**
Start PostgreSQL (`prediction_audit`), MLflow (`:5001`), and the Gunicorn scoring API (`:5000`) with one command:
```bash
docker compose up --build
```
Visit:
* **Landing Page & Web Portal:** [http://127.0.0.1:5000/](http://127.0.0.1:5000/)
* **JSON Scoring API:** `POST http://127.0.0.1:5000/api/v1/score`
* **Health & Prometheus Metrics:** `GET /health` | `GET /metrics` | `GET /monitoring`
* **MLflow Tracking UI:** [http://127.0.0.1:5001/](http://127.0.0.1:5001/)

---

## Project Structure

```text
Credit-Risk-Scoring-&-Governance-Engine/
├── .github/workflows/ci-cd.yml         # Ruff, Bandit, Pytest, Governance Gate & Docker build
├── app.py                              # Gunicorn entrypoint re-exporting Flask app
├── application.py                      # Flask portal + /api/v1/score + /health + /metrics
├── docker-compose.yml                  # Unified Postgres + MLflow + Scoring API stack
├── Dockerfile                          # Production container with non-root user & HEALTHCHECK
├── main.py                             # End-to-end training & drift baseline runner
├── requirements.txt                    # Project Python dependencies
├── setup.py                            # Package setup configuration (RSGE)
├── artifacts/                          # Serialized models, reports & splits
│   ├── model.pkl                       # Calibrated classification model
│   ├── calibrated_model.pkl            # Calibrated model backup artifact
│   ├── explainer.pkl                   # SHAP TreeExplainer for top-3 risk drivers
│   ├── preprocessor.pkl                # Fitted feature preprocessing pipeline
│   ├── model_metadata.json             # Model version, threshold & test metrics
│   ├── governance_report.json          # Leaderboard, calibration, cost & fairness audit
│   ├── drift_report.json               # PSI/KS feature & score drift baseline
│   ├── train.csv / val.csv / test.csv  # Stratified 70/15/15 splits
├── etl_pipeline/                       # Dedicated Airflow ETL & Drift Subsystem
│   ├── main.py                         # Standalone ETL pipeline runner
│   ├── dags/
│   │   ├── etl_credit_card_default.py  # Airflow ETL DAG (TaskFlow API)
│   │   └── monitor_credit_drift.py     # Scheduled 7-day PSI/KS drift DAG
├── src/
│   └── RSGE/                           # Core ML, Governance & Serving Package
│       ├── components/
│       │   ├── data_ingestion.py       # Stratified 70/15/15 split ingestion
│       │   ├── data_transformation.py  # Feature engineering, correlation & MI selection
│       │   ├── model_trainer.py        # Multi-model tuning, calibration & cost threshold
│       │   ├── governance_auditor.py   # 4/5ths fairness audit, SHAP, gate & MLflow logging
│       │   └── model_monitering.py     # Core PSI/KS statistical engine
│       ├── monitoring/
│       │   └── drift_detector.py       # 7-day PostgreSQL vs. train.csv PSI/KS detector
│       ├── utils/
│       │   ├── __init__.py             # Serialization, SQL reader & model evaluation
│       │   └── audit_logger.py         # PostgreSQL prediction_audit JSONB logger
│       └── pipelines/
│           ├── prediction_pipeline.py  # Real-time inference & explanation wrapper
│           ├── explanation_pipeline.py # Borrower-level driver explanations & plots
│           └── training_pipeline.py    # Modular training runner
├── templates/                          # HTML/CSS/JS user interface templates
└── tests/                              # Pytest app, contract & governance tests
```

---

## Contributing

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## Contact & Support

**Harshal** - [harshal3558@gmail.com](mailto:harshal3558@gmail.com)  
Project Repository: [Credit Risk Scoring & Governance Engine (RSGE)](https://github.com/harshal3558/Credit-Risk-Scoring-Governance-Engine)
