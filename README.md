
[![Fraud Detection CI](https://github.com/jeevakpq/intelligent-financial-fraud-detection-mlops/actions/workflows/tests.yml/badge.svg)](https://github.com/jeevakpq/intelligent-financial-fraud-detection-mlops/actions/workflows/tests.yml)

# Intelligent Financial Fraud Detection & Risk Scoring System

An end-to-end Machine Learning and MLOps project for detecting potentially fraudulent credit card transactions, generating fraud probability scores, assigning risk levels, serving predictions through a REST API, and monitoring production data for distribution drift.

## 🚀 Live Application

The Intelligent Financial Fraud Detection & Risk Scoring System is deployed as a cloud-hosted application.

| Component | Deployment | Link |
|---|---|---|
| Frontend Dashboard | Streamlit Community Cloud | [Open Live Application](https://intelligent-financial-fraud-detection-mlopsgit-u2ghnk2uyoku5ad.streamlit.app/) |
| Backend REST API | Render | [Open FastAPI Backend](https://intelligent-financial-fraud-detection-447a.onrender.com/) |
| Interactive API Documentation | FastAPI Swagger UI | [Explore API Documentation](https://intelligent-financial-fraud-detection-447a.onrender.com/docs) |
| Source Code | GitHub | [View Repository](https://github.com/jeevakpq/intelligent-financial-fraud-detection-mlops) |

### Cloud Deployment Architecture

- **Frontend:** Streamlit Community Cloud
- **Backend:** FastAPI hosted on Render
- **Model:** Trained XGBoost classifier loaded by the backend
- **Explainability:** SHAP
- **Containerization:** Docker
- **Communication:** HTTP REST API

The Streamlit frontend communicates with the deployed FastAPI backend through the `API_BASE_URL` Streamlit secret.

The application provides interactive transaction prediction, fraud probability estimation, risk categorization, SHAP-based explanations, and monitoring dashboards.

**Deployment verification:** The deployed application was tested for backend connectivity, model loading, transaction prediction, explainability, and monitoring.

**Hosting:** Both services use free hosting tiers and are subject to provider resource and availability limitations.

## Project Overview

Credit card fraud detection is a highly imbalanced classification problem in which fraudulent transactions represent a very small proportion of all transactions.

This project implements an end-to-end machine learning pipeline using Logistic Regression, Random Forest, and XGBoost to identify potentially fraudulent transactions.

XGBoost was selected as the final model based on validation Average Precision. The trained model is integrated with FastAPI for real-time inference, probability-based risk categorization, prediction logging, monitoring summaries, and statistical data drift detection.

The application is containerized using Docker and includes automated API testing with Pytest.

### Key Features

- Exploratory Data Analysis (EDA) and data preprocessing.
- Handling highly imbalanced classification data.
- Training and comparison of multiple machine learning models.
- Model selection using validation Average Precision.
- Classification threshold optimization using validation data.
- Fraud probability prediction and risk categorization.
- Model persistence using Joblib.
- REST API development using FastAPI.
- Input validation using Pydantic.
- Prediction logging and latency monitoring.
- Data drift detection using Kolmogorov–Smirnov (KS) tests and Population Stability Index (PSI).
- Docker containerization.
- Automated API testing using Pytest.
- Automated API testing through GitHub Actions on pushes and pull requests.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Model Persistence | Joblib |
| Explainable AI | SHAP |
| API Development | FastAPI, Pydantic, Uvicorn |
| Frontend Development | Streamlit |
| Statistical Monitoring | SciPy, KS Test, PSI, Benjamini–Hochberg Correction |
| Experimentation | Jupyter Notebook |
| Testing | Pytest, FastAPI TestClient |
| Containerization | Docker |
| Backend Deployment | Render |
| Frontend Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |
| CI/CD | GitHub Actions |

## Project Architecture

![Intelligent Financial Fraud Detection System Architecture](images/fraud_detection_architecture.png)

The following diagram illustrates the end-to-end architecture of the Intelligent Financial Fraud Detection & Risk Scoring System, from transaction ingestion and fraud prediction to risk scoring and model monitoring.

```mermaid
flowchart TB
    A["Transaction Input<br/>Time, V1–V28, Amount"]

    subgraph Docker["Docker Container"]
        subgraph API["FastAPI Application"]
            B["Pydantic Validation<br/>TransactionInput"]
            C["Feature Preparation<br/>Pandas DataFrame"]
            D["XGBoost Model<br/>fraud_detection_model.joblib"]
            E["Fraud Probability<br/>predict_proba()"]
            F["Classification<br/>Saved Threshold"]
            G["Risk Scoring<br/>Low / Medium / High"]
            H["Prediction Response<br/>JSON"]
            I["Prediction Logging<br/>prediction_logs.csv"]
            J["Monitoring Summary<br/>Prediction Counts & Latency"]
            K["Drift Detection<br/>KS Test + PSI"]
        end
    end

    L["Reference Dataset<br/>reference_data.csv"]
    M["Production Prediction Logs"]
    N["Client / Swagger UI<br/>HTTP Response"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    E --> G
    F --> H
    G --> H
    H --> N
    H --> I
    I --> J
    I --> M
    L --> K
    M --> K
```
## End-to-End Application Architecture

The application follows a modular client-server architecture connecting a Streamlit frontend with a FastAPI backend.

### End-to-End Workflow

1. **User Interface:** Users interact with the Streamlit dashboard to select demo transactions and view predictions.
2. **Transaction Input:** The selected transaction's 30 model input features are sent to the backend through an HTTP REST API request.
3. **API Processing:** FastAPI validates the transaction input using Pydantic schemas.
4. **Model Inference:** The trained XGBoost classifier generates a fraud probability score.
5. **Risk Classification:** The prediction score is compared against the optimized classification threshold to determine the predicted class and risk category.
6. **Explainability:** SHAP calculates feature contributions to help interpret individual predictions.
7. **Monitoring:** The backend records prediction information and provides monitoring statistics and feature-level data drift analysis.
8. **Result Visualization:** Streamlit displays prediction results, risk categories, SHAP explanations, and monitoring information.

### Deployment Architecture

- **Frontend:** Streamlit Community Cloud
- **Backend:** Render Web Service
- **API Communication:** HTTP REST API
- **Containerization:** Docker
- **Machine Learning Model:** XGBoost
- **Explainability:** SHAP

## Dataset

**Credit Card Fraud Detection Dataset (ULB)**

The project uses the publicly available European credit card transactions dataset.

### Dataset Information

| Description | Value |
|---|---:|
| Original records | 284,807 |
| Input features | 30 |
| Target column | `Class` |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |

The dataset contains the following features:

- `Time`: Seconds elapsed between the first transaction and the transaction.
- `V1`–`V28`: Anonymized numerical features obtained through PCA transformation.
- `Amount`: Transaction amount.
- `Class`: Target variable (0 = Legitimate, 1 = Fraud).
- `Dataset source`: [Credit Card Fraud Detection - Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

### Data Cleaning

The dataset was checked for missing values and duplicate records.

- No missing values were identified.
- 1,081 duplicate occurrences were identified and removed.
- Cleaned dataset: 283,726 records.
- Legitimate transactions after cleaning: 283,253.
- Fraudulent transactions after cleaning: 473.

The original dataset is not included in this repository because of its size.

Download the Credit Card Fraud Detection dataset from Kaggle and place `creditcard.csv` inside:

```text
data/
└── raw/
    └── creditcard.csv
```

## Machine Learning Methodology

The project follows a structured machine learning workflow.

1. Business understanding and exploratory data analysis.
2. Data cleaning and duplicate removal.
3. Stratified train, validation, and test splitting.
4. Feature preprocessing.
5. Logistic Regression baseline model.
6. Random Forest classification.
7. XGBoost classification.
8. Model comparison using validation Average Precision.
9. Classification threshold selection using validation F1-score.
10. Final evaluation on the held-out test dataset.
11. Model serialization using Joblib.

### Model Selection

Three classification algorithms were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

XGBoost was selected as the final model because it achieved the highest validation Average Precision.

| Model | Validation Average Precision |
|---|---:|
| Logistic Regression | 0.7876 |
| Random Forest | 0.8797 |
| XGBoost | 0.8811 |

The final classification threshold was selected using validation data.

### Final Model Performance

The final selected model is an **XGBoost classifier**.

It was evaluated on an untouched, stratified test dataset containing 56,746 transactions.

| Metric | Test Result |
|---|---:|
| Precision | 95.95% |
| Recall | 74.74% |
| F1-score | 84.02% |
| Average Precision (AP) | 0.8206 |
| Classification Threshold | 0.94215 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,648 | 3 |
| Actual Fraud | 24 | 71 |

The model detected 71 of the 95 fraudulent transactions in the test dataset, with 3 false positives and 24 false negatives.

The model was selected using validation performance, and the classification threshold was selected using validation data. The test set was reserved for final evaluation.

## Model Persistence

The selected XGBoost model and its associated metadata are saved using Joblib.

The model artifact contains:

- Trained XGBoost model.
- Classification threshold.
- Feature names.
- Selected model name.
- Validation metrics.
- Test metrics.

Artifact location:

```text
models/
└── fraud_detection_model.joblib
```

The saved artifact is loaded by the FastAPI application during startup.

## Risk Scoring

The API calculates fraud probability using the trained XGBoost classifier.

The classification threshold is approximately **0.94215**, selected using validation data.

The prediction response includes:

- Fraud probability.
- Classification threshold.
- Predicted class.
- Prediction label.
- Risk category.

### Risk Categorization

Risk categories are assigned using independent probability bands.

| Fraud Probability | Risk Category |
|---|---|
| Below 0.30 | Low |
| 0.30 to below 0.70 | Medium |
| 0.70 or above | High |

**Important:** Binary fraud classification and risk categorization use separate thresholds.

For example, a transaction with a fraud probability of 0.80 can be categorized as High risk while its binary prediction remains Legitimate because the model's classification threshold is approximately 0.94215.

These risk categories are project-defined operational labels, not calibrated financial risk ratings.

## FastAPI Application

The trained XGBoost model is deployed through a REST API using FastAPI.

## API Documentation

The FastAPI backend exposes REST endpoints for fraud prediction, model explainability, health monitoring, and data drift analysis.

Base URL:

`https://intelligent-financial-fraud-detection-447a.onrender.com`

Interactive documentation: [FastAPI Swagger UI](https://intelligent-financial-fraud-detection-447a.onrender.com/docs)

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Returns API status message |
| GET | `/health` | Checks API health and ML model availability |
| POST | `/predict` | Predicts transaction fraud probability and risk category |
| POST | `/explain` | Generates SHAP-based feature explanations |
| GET | `/monitoring/summary` | Retrieves prediction monitoring statistics |
| GET | `/monitoring/drift` | Checks feature-level data drift |

### Fraud Prediction Example

```json
{
  "fraud_probability": 0.00291,
  "threshold": 0.942150354385376,
  "predicted_class": 0,
  "prediction": "Legitimate",
  "risk_category": "Low"
}
```

### Health Check Response

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### Interactive API Documentation

FastAPI automatically generates interactive Swagger documentation.

```text
http://localhost:8000/docs
```

### Prediction Workflow

1. Receive transaction features through a POST request.
2. Validate the input using Pydantic.
3. Convert the transaction into a Pandas DataFrame.
4. Generate fraud probability using the trained XGBoost model.
5. Apply the saved classification threshold.
6. Assign a probability-based risk category.
7. Record prediction details and processing latency.
8. Return the prediction response as JSON.

### Fraud Prediction Example (Docker Verification)

```json
{
    "fraud_probability": 0.999586,
    "threshold": 0.942150354385376,
    "predicted_class": 1,
    "prediction": "Fraud",
    "risk_category": "High"
}
```

This example was verified against the running Docker container.

## Prediction Logging and Monitoring

The application records transaction features and prediction metadata in a CSV file.

Logged information includes:

- Transaction feature values.
- Prediction timestamp.
- Fraud probability.
- Classification threshold.
- Predicted class.
- Prediction label.
- Risk category.
- Prediction-processing latency.

The monitoring summary endpoint provides:

- Total prediction count.
- Fraud and legitimate prediction counts.
- Low-, medium-, and high-risk counts.
- Average fraud probability.
- Average, minimum, and maximum prediction latency.

Prediction logs are stored in:

```text
monitoring/
└── prediction_logs.csv
```

## Data Drift Monitoring

The project implements statistical monitoring to identify changes in incoming transaction feature distributions.

The reference dataset is derived from training data, while simulated production data is used to demonstrate monitoring.

### Monitoring Methods

**1. Kolmogorov–Smirnov (KS) Test**

Compares reference and production feature distributions to identify statistically significant distribution changes.

Benjamini–Hochberg correction is applied to adjust for multiple feature comparisons.

**2. Population Stability Index (PSI)**

Measures changes in feature distributions using reference-defined quantile bins.

### PSI Interpretation

| PSI Value | Interpretation |
|---|---|
| Below 0.10 | Stable |
| 0.10–0.25 | Moderate drift |
| Above 0.25 | Significant drift |

The drift endpoint evaluates the latest 1,000 complete production transaction records against the reference dataset.

### Drift Experiment

A controlled experiment was conducted by introducing a threefold increase in transaction amounts.

The experiment detected significant drift in the `Amount` feature using both KS and PSI.

**Important:** The drift experiment used simulated production data. Statistical drift indicates changes in feature distributions; it does not independently establish concept drift or degraded model performance.

## Docker Deployment

The FastAPI application is containerized using Docker.

### Build Docker Image

Run the following command from the project root:

```powershell
docker build -t fraud-detection-api:2.0 .
```

### Run Docker Container

```powershell
docker run -d `
  --name fraud-detection-container `
  -p 8000:8000 `
  -v "${PWD}/monitoring:/app/monitoring" `
  fraud-detection-api:2.0
```

The monitoring directory is mounted from the host so prediction logs persist outside the container.

### Verify Container

```powershell
docker ps
```

### View Container Logs

```powershell
docker logs fraud-detection-container
```

### Access API Documentation

Open:

```text
http://localhost:8000/docs
```

### Docker Verification

The following functionality was verified in the running Docker container:

- Successful application startup.
- Successful loading of the trained XGBoost model.
- Health endpoint response.
- Fraud prediction.
- Legitimate prediction.
- Risk categorization.
- Prediction logging.
- Monitoring summary endpoint.
- Data drift endpoint response.

The fraudulent transaction verification returned:

```json
{
    "fraud_probability": 0.999586,
    "threshold": 0.942150354385376,
    "predicted_class": 1,
    "prediction": "Fraud",
    "risk_category": "High"
}
```

## Local Setup

### 1. Clone Repository

```bash
git clone https://github.com/jeevakpq/intelligent-financial-fraud-detection-mlops.git
cd intelligent-financial-fraud-detection-mlops
```

### 2. Create Virtual Environment

```powershell
python -m venv .venv
```

### 3. Activate Virtual Environment

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

For running automated tests, install the development dependencies if they are not already installed:

```bash
pip install pytest httpx
```

### 5. Download Dataset

Download the ULB Credit Card Fraud Detection dataset from Kaggle.

Place `creditcard.csv` inside:

```text
data/raw/creditcard.csv
```

### 6. Start FastAPI

From the project root:

```bash
uvicorn app.main:app --reload
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```
### 7. Start Streamlit Frontend

Install frontend dependencies:

```bash
pip install -r frontend/requirements.txt
```

Configure the backend API URL in `.streamlit/secrets.toml`:

```toml
API_BASE_URL = "http://localhost:8000"
```

Start the Streamlit application:

```bash
streamlit run frontend/streamlit_app.py
```

The frontend will be available at:

```text
http://localhost:8501
```

## Automated Testing

The API test suite is implemented using Pytest and FastAPI TestClient.

Run the tests from the project root:

```powershell
python -m pytest -v
```

### Test Coverage

The 25 automated tests cover:

- Home endpoint.
- Health endpoint.
- Legitimate transaction prediction.
- Fraudulent transaction prediction.
- Negative transaction amount validation.
- Missing transaction feature validation.
- NaN and infinity input handling.
- High-risk transaction classification.
- Monitoring summary functionality.
- Prediction logging.
- Missing reference and production files.
- Insufficient drift-monitoring data.
- Missing feature validation.
- Successful drift-monitoring execution.

### Latest Test Results

```text
25 passed, 1 warning
```

All 25 API tests passed in the latest test execution.

The warning relates to a Starlette TestClient dependency deprecation and did not affect test execution.

## Repository Structure

```text
intelligent-financial-fraud-detection-mlops/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── drift_monitor.py
│
├── frontend/
│   ├── streamlit_app.py
│   ├── requirements.txt
│   └── data/
│       └── demo_transactions.csv
│
├── data/
│   └── raw/
│       └── creditcard.csv              # Download separately
│
├── models/
│   └── fraud_detection_model.joblib
│
├── monitoring/
│   ├── reference_data.csv
│   └── prediction_logs.csv             # Generated at runtime
│
├── notebooks/
│   └── 01_fraud_detection_professional_clean.ipynb
│
├── scripts/
│   └── create_demo_data.py
│
├── images/
│   ├── fraud_detection_architecture.png
│   ├── global_shap_beeswarm.png
│   ├── global_shap_importance.png
│   └── local_shap_waterfall.png
│
├── test/
│   └── test_api.py
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

## Limitations

- Dataset features `V1`–`V28` are anonymized, limiting business interpretability.
- The dataset is historical and may not represent all real-world transaction patterns.
- Production monitoring has been demonstrated using simulated data.
- The drift endpoint requires sufficient complete production records.
- Data drift detection does not automatically retrain the model.
- Model predictions should be treated as decision-support signals rather than definitive fraud determinations.
- The system has not been validated for real financial transaction processing at production scale.

## Future Enhancements

- Integrate MLflow for centralized model and experiment tracking.
- Implement automated model retraining workflows.
- Add concept drift and model performance monitoring using verified production labels.
- Extend the existing GitHub Actions CI workflow with automated deployment.
- Add authentication, authorization, and API rate limiting.
- Build a real-time monitoring dashboard.
- Implement persistent production-grade storage for transaction logs.

---

## Project Information

**Project:** Intelligent Financial Fraud Detection & Risk Scoring System

**Primary Model:** XGBoost Classifier

**Focus Areas:** Machine Learning | Fraud Detection | Model Evaluation | FastAPI | MLOps | Data Drift Monitoring | Docker | Pytest