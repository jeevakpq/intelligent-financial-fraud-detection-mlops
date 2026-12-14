
from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict
import logging
import os
import csv
from datetime import datetime
import time

from app.drift_monitor import (
    generate_drift_report,
    generate_drift_summary
)

# Configure application logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger("fraud_detection_api")

# Initialize FastAPI application
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="API for detecting fraudulent credit card transactions",
    version="1.0.0"
)

# Load saved model artifacts
artifacts = joblib.load("models/fraud_detection_model.joblib")

# Data drift monitoring configuration

REFERENCE_DATA_PATH = "monitoring/reference_data.csv"

PREDICTION_LOG_PATH = "monitoring/prediction_logs.csv"

DRIFT_BATCH_SIZE = 1000

model = artifacts["model"]
threshold = artifacts["threshold"]
feature_names = artifacts["feature_names"]

logger.info("Fraud Detection API started successfully")
logger.info("Trained ML model loaded successfully")
logger.info("Classification threshold: %.3f", threshold)

# Prediction history logging function
def log_prediction(
    transaction_data,
    fraud_probability,
    threshold,
    predicted_class,
    prediction_label,
    risk_category,
    prediction_latency_ms
):

    log_file = "monitoring/prediction_logs.csv"

    # Create monitoring directory
    os.makedirs("monitoring", exist_ok=True)

    # Define transaction feature columns
    fieldnames = feature_names + [
        "timestamp",
        "fraud_probability",
        "threshold",
        "predicted_class",
        "prediction",
        "risk_category",
        "prediction_latency_ms"
    ]

    # Check whether CSV already exists
    file_exists = os.path.exists(log_file)

    write_header = (
        not file_exists or os.path.getsize(log_file) == 0
    )

    # Append prediction details
    with open(
        log_file,
        mode="a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        if write_header:
            writer.writeheader()

        # Combine transaction features and prediction metadata
        log_data = {
            **transaction_data,
            "timestamp": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "fraud_probability": round(
                float(fraud_probability), 6
            ),
            "threshold": threshold,
            "predicted_class": predicted_class,
            "prediction": prediction_label,
            "risk_category": risk_category,
            "prediction_latency_ms": round(
                float(prediction_latency_ms), 3
            )
        }

        writer.writerow(log_data)


class TransactionInput(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    Time: float
    

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    Amount: float = Field(ge=0, allow_inf_nan=False)


# Root endpoint
@app.get("/")
def home():
    return {
        "message": "Credit Card Fraud Detection API is running"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

# Create the prediction endpoint



@app.post("/predict")
def predict_transaction(transaction: TransactionInput):

    # Start measuring prediction processing time
    start_time = time.perf_counter()

    logger.info("Received a new transaction prediction request")

    # Convert incoming transaction data into a dictionary
    transaction_data = transaction.model_dump()

    # Convert dictionary into a DataFrame
    input_df = pd.DataFrame(
        [transaction_data],
        columns=feature_names
    )

    # Predict fraud probability
    fraud_probability = model.predict_proba(input_df)[0, 1]

    logger.info(
        "Fraud probability calculated: %.6f",
        fraud_probability
    )

    # Apply the selected threshold
    predicted_class = int(fraud_probability >= threshold)

    # Convert prediction into readable output
    prediction_label = (
        "Fraud" if predicted_class == 1 else "Legitimate"
    )

    # Assign risk category using independent probability bands
    if fraud_probability < 0.30:
        risk_category = "Low"

    elif fraud_probability < 0.70:
        risk_category = "Medium"

    else:
        risk_category = "High"

    # Log completed prediction
    logger.info(
        "Prediction completed | Prediction: %s | Risk: %s | Probability: %.6f",
        prediction_label,
        risk_category,
        fraud_probability
    )

    # Calculate prediction processing time
    end_time = time.perf_counter()

    prediction_latency = (end_time - start_time) * 1000

    logger.info(
        "Prediction latency: %.3f ms",
        prediction_latency
    )

    # Save prediction details to CSV
    log_prediction(
    transaction_data=transaction_data,
    fraud_probability=fraud_probability,
    threshold=threshold,
    predicted_class=predicted_class,
    prediction_label=prediction_label,
    risk_category=risk_category,
    prediction_latency_ms=prediction_latency
)

    logger.info("Prediction details saved to CSV successfully")

    # Return JSON response
    return {
        "fraud_probability": round(float(fraud_probability), 6),
        "threshold": threshold,
        "predicted_class": predicted_class,
        "prediction": prediction_label,
        "risk_category": risk_category
    }





@app.get("/monitoring/summary")
def monitoring_summary():

    logger.info("Monitoring summary requested")

    log_file = "monitoring/prediction_logs.csv"

    # Check whether the prediction log file exists
    if not os.path.exists(log_file):
        return {
            "message": "No prediction history available",
            "total_predictions": 0
        }

    # Read prediction history
    df_logs = pd.read_csv(log_file)

    # Handle an empty CSV file
    if df_logs.empty:
        return {
            "message": "No prediction history available",
            "total_predictions": 0
        }

    # Calculate total predictions
    total_predictions = len(df_logs)

    # Count fraud and legitimate predictions
    fraud_predictions = int(
        (df_logs["predicted_class"] == 1).sum()
    )

    legitimate_predictions = int(
        (df_logs["predicted_class"] == 0).sum()
    )

    # Count risk categories
    risk_counts = df_logs["risk_category"].value_counts()

    low_risk = int(risk_counts.get("Low", 0))
    medium_risk = int(risk_counts.get("Medium", 0))
    high_risk = int(risk_counts.get("High", 0))

    # Calculate average fraud probability
    average_probability = float(
        df_logs["fraud_probability"].mean()
    )

    # Calculate prediction latency metrics
    latency_data = pd.to_numeric(
        df_logs["prediction_latency_ms"],
        errors="coerce"
    ).dropna()

    if not latency_data.empty:

        average_latency = float(latency_data.mean())
        minimum_latency = float(latency_data.min())
        maximum_latency = float(latency_data.max())

    else:

        average_latency = 0.0
        minimum_latency = 0.0
        maximum_latency = 0.0

    # Log monitoring summary
    logger.info(
        "Monitoring summary generated | Total predictions: %d",
        total_predictions
    )

    return {
        "total_predictions": total_predictions,
        "fraud_predictions": fraud_predictions,
        "legitimate_predictions": legitimate_predictions,
        "low_risk": low_risk,
        "medium_risk": medium_risk,
        "high_risk": high_risk,
        "average_fraud_probability": round(
            average_probability, 6
        ),
        "average_prediction_latency_ms": round(average_latency, 3),
        "minimum_prediction_latency_ms": round(minimum_latency, 3),
        "maximum_prediction_latency_ms": round(maximum_latency, 3)
    }


@app.get("/monitoring/drift")
def monitor_data_drift():

    # Step 1: Check whether reference data exists
    if not os.path.exists(REFERENCE_DATA_PATH):
        raise HTTPException(
            status_code=404,
            detail="Reference dataset not found."
        )

    # Step 2: Check whether production logs exist
    if not os.path.exists(PREDICTION_LOG_PATH):
        raise HTTPException(
            status_code=404,
            detail="Production prediction logs not found."
        )

    try:
        # Step 3: Load datasets
        reference_data = pd.read_csv(REFERENCE_DATA_PATH)
        production_logs = pd.read_csv(PREDICTION_LOG_PATH)

        # Step 4: Validate reference features
        if not set(feature_names).issubset(reference_data.columns):
            raise HTTPException(
                status_code=400,
                detail="Reference dataset has missing features."
            )

        # Step 5: Extract only transaction features
        reference_data = reference_data[feature_names].copy()

        if not set(feature_names).issubset(production_logs.columns):
            raise HTTPException(
                status_code=400,
                detail="Production logs have missing transaction features."
            )

        production_data = production_logs[feature_names].copy()

        # Step 6: Convert feature values to numeric
        reference_data = reference_data.apply(
            pd.to_numeric, errors="coerce"
        )

        production_data = production_data.apply(
            pd.to_numeric, errors="coerce"
        )

        # Step 7: Remove incomplete and non-finite transactions
        reference_data = reference_data.replace(
            [float("inf"), float("-inf")], float("nan")
        ).dropna()

        production_data = production_data.replace(
            [float("inf"), float("-inf")], float("nan")
        ).dropna()

        # Step 8: Select the latest complete production batch
        production_data = production_data.tail(DRIFT_BATCH_SIZE)

        available_records = len(production_data)

        # Step 9: Check minimum batch size
        if available_records < DRIFT_BATCH_SIZE:
            return {
                "status": "insufficient_data",
                "message": "Not enough complete production transactions for drift analysis.",
                "required_records": DRIFT_BATCH_SIZE,
                "available_records": available_records
            }

        # Step 10: Generate drift report
        drift_report = generate_drift_report(
            reference_data,
            production_data
        )

        # Step 11: Generate drift summary
        drift_summary = generate_drift_summary(drift_report)

        # Step 12: Convert report to JSON-compatible records
        drift_records = drift_report.astype(object).where(
            pd.notna(drift_report), None
        ).to_dict(orient="records")

        # Step 13: Return results
        return {
            "status": "success",
            "monitoring_window": {
                "required_records": DRIFT_BATCH_SIZE,
                "records_analyzed": available_records
            },
            "summary": drift_summary,
            "features": drift_records
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Data drift monitoring failed")

        raise HTTPException(
            status_code=500,
            detail="An error occurred during data drift monitoring."
        ) from error

