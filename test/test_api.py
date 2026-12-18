from fastapi.testclient import TestClient
from app.main import app
import app.main as main
import pytest
import pandas as pd
import numpy as np

# Create a test client
client = TestClient(app)

@pytest.fixture
def valid_transaction():
    return {
        "Time": 0.0,
        "V1": -1.3598071336738,
        "V2": -0.0727811733098497,
        "V3": 2.53634673796914,
        "V4": 1.37815522427443,
        "V5": -0.338320769942518,
        "V6": 0.462387777762292,
        "V7": 0.239598554061257,
        "V8": 0.0986979012610507,
        "V9": 0.363786969611213,
        "V10": 0.0907941719789316,
        "V11": -0.551599533260813,
        "V12": -0.617800855762348,
        "V13": -0.991389847235408,
        "V14": -0.311169353699879,
        "V15": 1.46817697209427,
        "V16": -0.470400525259478,
        "V17": 0.207971241929242,
        "V18": 0.0257905801985591,
        "V19": 0.403992960255733,
        "V20": 0.251412098239705,
        "V21": -0.018306777944153,
        "V22": 0.277837575558899,
        "V23": -0.110473910188767,
        "V24": 0.0669280749146731,
        "V25": 0.128539358273528,
        "V26": -0.189114843888824,
        "V27": 0.133558376740387,
        "V28": -0.0210530534538215,
        "Amount": 149.62
    }

def test_home_endpoint():

    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "Credit Card Fraud Detection API is running"
    }

def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "healthy",
        "model_loaded": True
    }

def test_predict_legitimate_transaction(
    valid_transaction,
    tmp_path,
    monkeypatch
):
    # Isolate prediction logs in a temporary directory
    monkeypatch.chdir(tmp_path)

    # Send a legitimate transaction to the prediction endpoint
    response = client.post(
        "/predict",
        json=valid_transaction
    )

    # Verify successful response
    assert response.status_code == 200

    result = response.json()

    # Verify prediction response structure
    assert "fraud_probability" in result
    assert "threshold" in result
    assert "predicted_class" in result
    assert "prediction" in result
    assert "risk_category" in result

    # Verify legitimate transaction classification
    assert result["predicted_class"] == 0
    assert result["prediction"] == "Legitimate"

    # Verify production prediction log
    assert (tmp_path / "monitoring" / "prediction_logs.csv").exists()

def test_predict_fraudulent_transaction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    transaction = {
        "Time": 406.0,
        "V1": -2.3122265423263,
        "V2": 1.95199201064158,
        "V3": -1.60985073229769,
        "V4": 3.9979055875468,
        "V5": -0.522187864667764,
        "V6": -1.42654531920595,
        "V7": -2.53738730624579,
        "V8": 1.39165724829804,
        "V9": -2.77008927719433,
        "V10": -2.77227214465915,
        "V11": 3.20203320709635,
        "V12": -2.89990738849473,
        "V13": -0.595221881324605,
        "V14": -4.28925378244217,
        "V15": 0.389724120274487,
        "V16": -1.14074717980657,
        "V17": -2.83005567450437,
        "V18": -0.0168224681808257,
        "V19": 0.416955705037907,
        "V20": 0.126910559061474,
        "V21": 0.517232370861764,
        "V22": -0.0350493686052974,
        "V23": -0.465211076182388,
        "V24": 0.320198198514526,
        "V25": 0.0445191674731724,
        "V26": 0.177839798284401,
        "V27": 0.261145002567677,
        "V28": -0.143275874698919,
        "Amount": 0.0
    }

    response = client.post("/predict", json=transaction)

    assert response.status_code == 200

    result = response.json()

    # Verify response fields
    assert "fraud_probability" in result
    assert "threshold" in result
    assert "predicted_class" in result
    assert "prediction" in result
    assert "risk_category" in result

    # Verify fraud prediction
    assert result["predicted_class"] == 1
    assert result["prediction"] == "Fraud"

    # Verify Medium-risk classification
    # Verify High-risk classification
    assert result["risk_category"] == "High"
    assert result["fraud_probability"] >= 0.70

    # Verify fraud probability exceeds classification threshold
    assert result["fraud_probability"] >= result["threshold"]

def test_negative_transaction_amount(valid_transaction):

    valid_transaction["Amount"] = -500

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 422

def test_missing_transaction_feature(valid_transaction):

    # Remove the V14 feature
    valid_transaction.pop("V14")

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 422

    error_details = response.json()["detail"]

    assert any(
        error["loc"][-1] == "V14" and error["type"] == "missing"
        for error in error_details
    )

def test_invalid_nan_feature(valid_transaction):

    valid_transaction["V14"] = "NaN"

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 422

    error_details = response.json()["detail"]

    assert any(
        error["loc"][-1] == "V14"
        and error["type"] == "finite_number"
        for error in error_details
    )

@pytest.mark.parametrize("invalid_value", ["Infinity", "-Infinity"])
def test_infinite_feature_values(valid_transaction, invalid_value):

    valid_transaction["V14"] = invalid_value

    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 422

def test_predict_high_risk_transaction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    transaction = {
        "Time": 56650.0,
        "V1": -8.7620833940977,
        "V2": 2.79103028235041,
        "V3": -7.68276685719257,
        "V4": 6.99121396498416,
        "V5": -5.23069545140333,
        "V6": -0.357387950702527,
        "V7": -9.68562145610769,
        "V8": 1.74933494530821,
        "V9": -4.49567886484426,
        "V10": -7.86450647898838,
        "V11": 4.77414774007074,
        "V12": -8.24589788162945,
        "V13": -1.33349186005079,
        "V14": -7.97425052332349,
        "V15": -0.39879894749855,
        "V16": -7.24434047432354,
        "V17": -12.7600939511044,
        "V18": -4.82474022298701,
        "V19": 2.83699299496563,
        "V20": -0.460389538640294,
        "V21": -0.0905267878788197,
        "V22": 0.34858962816605,
        "V23": 0.0511323900482543,
        "V24": -0.41542987238242,
        "V25": 0.219665266254896,
        "V26": 0.330020364891881,
        "V27": -0.0282517554687547,
        "V28": -0.156270272972183,
        "Amount": 7.52
    }

    response = client.post("/predict", json=transaction)

    assert response.status_code == 200

    result = response.json()

    # Verify fraud prediction
    assert result["predicted_class"] == 1
    assert result["prediction"] == "Fraud"

    # Verify High-risk classification
    assert result["risk_category"] == "High"
    assert result["fraud_probability"] >= 0.70
    assert result["fraud_probability"] <= 1.0


def test_monitoring_summary_missing_file(tmp_path, monkeypatch):
    # Use a temporary working directory
    monkeypatch.chdir(tmp_path)

    response = client.get("/monitoring/summary")

    assert response.status_code == 200

    result = response.json()

    assert result["total_predictions"] == 0
    assert result["message"] == "No prediction history available"


def test_monitoring_summary_empty_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # Create an empty prediction history CSV with only column headers
    monitoring_dir = tmp_path / "monitoring"
    monitoring_dir.mkdir()

    csv_file = monitoring_dir / "prediction_logs.csv"

    csv_file.write_text(
        "timestamp,fraud_probability,threshold,predicted_class,"
        "prediction,risk_category,prediction_latency_ms\n",
        encoding="utf-8"
    )

    response = client.get("/monitoring/summary")

    assert response.status_code == 200

    result = response.json()

    assert result["total_predictions"] == 0
    assert result["message"] == "No prediction history available"

def test_monitoring_summary_multiple_latency_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    monitoring_dir = tmp_path / "monitoring"
    monitoring_dir.mkdir()

    csv_file = monitoring_dir / "prediction_logs.csv"

    csv_file.write_text(
        "timestamp,fraud_probability,threshold,predicted_class,"
        "prediction,risk_category,prediction_latency_ms\n"
        "2026-12-13T10:00:00+00:00,0.10,0.305,0,Legitimate,Low,100\n"
        "2026-12-13T10:01:00+00:00,0.85,0.305,1,Fraud,High,200\n"
        "2026-12-13T10:02:00+00:00,0.20,0.305,0,Legitimate,Low,300\n",
        encoding="utf-8"
    )

    response = client.get("/monitoring/summary")

    assert response.status_code == 200

    result = response.json()

    assert result["total_predictions"] == 3
    assert result["fraud_predictions"] == 1
    assert result["legitimate_predictions"] == 2

    assert result["average_prediction_latency_ms"] == 200.0
    assert result["minimum_prediction_latency_ms"] == 100.0
    assert result["maximum_prediction_latency_ms"] == 300.0

def test_monitoring_summary_missing_latency_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    monitoring_dir = tmp_path / "monitoring"
    monitoring_dir.mkdir()

    csv_file = monitoring_dir / "prediction_logs.csv"

    csv_file.write_text(
        "timestamp,fraud_probability,threshold,predicted_class,"
        "prediction,risk_category,prediction_latency_ms\n"
        "2026-12-13T10:00:00+00:00,0.10,0.305,0,Legitimate,Low,\n"
        "2026-12-13T10:01:00+00:00,0.20,0.305,0,Legitimate,Low,\n",
        encoding="utf-8"
    )

    response = client.get("/monitoring/summary")

    assert response.status_code == 200

    result = response.json()

    assert result["total_predictions"] == 2

    assert result["average_prediction_latency_ms"] == 0.0
    assert result["minimum_prediction_latency_ms"] == 0.0
    assert result["maximum_prediction_latency_ms"] == 0.0

from app.main import app, log_prediction, feature_names

def test_log_prediction_creates_csv_with_header(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    # Create a sample transaction with all 30 features
    transaction_data = {
        feature: 0.0 for feature in feature_names
    }

    # Call the updated logging function
    log_prediction(
        transaction_data=transaction_data,
        fraud_probability=0.85,
        threshold=0.305,
        predicted_class=1,
        prediction_label="Fraud",
        risk_category="High",
        prediction_latency_ms=125.50
    )

    # Read the generated CSV
    df = pd.read_csv("monitoring/prediction_logs.csv")

    # Verify the CSV structure
    assert len(df.columns) == 37

    # Verify transaction features
    assert df.loc[0, "V1"] == 0.0
    assert df.loc[0, "Amount"] == 0.0

    # Verify prediction metadata
    assert df.loc[0, "prediction"] == "Fraud"
    assert df.loc[0, "risk_category"] == "High"
    assert df.loc[0, "prediction_latency_ms"] == 125.50

    print("Production feature logging test passed!")

# ============================================================
# DATA DRIFT MONITORING API TESTS
# ============================================================

def test_drift_monitoring_missing_reference_file(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    response = client.get("/monitoring/drift")

    assert response.status_code == 404

    assert response.json()["detail"] == "Reference dataset not found."

def test_drift_monitoring_missing_production_log(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    monitoring_dir = tmp_path / "monitoring"
    monitoring_dir.mkdir()

    # Create reference dataset
    reference_data = pd.DataFrame(
        np.random.default_rng(42).normal(
            size=(2000, len(feature_names))
        ),
        columns=feature_names
    )

    reference_data.to_csv(
        monitoring_dir / "reference_data.csv",
        index=False
    )

    response = client.get("/monitoring/drift")

    assert response.status_code == 404

    assert response.json()["detail"] == "Production prediction logs not found."

def test_drift_monitoring_insufficient_data(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    monitoring_dir = tmp_path / "monitoring"
    monitoring_dir.mkdir()

    rng = np.random.default_rng(42)

    # Create reference dataset
    reference_data = pd.DataFrame(
        rng.normal(size=(2000, len(feature_names))),
        columns=feature_names
    )

    reference_data.to_csv(
        monitoring_dir / "reference_data.csv",
        index=False
    )

    # Create only 5 complete production transactions
    production_data = pd.DataFrame(
        rng.normal(size=(5, len(feature_names))),
        columns=feature_names
    )

    production_data.to_csv(
        monitoring_dir / "prediction_logs.csv",
        index=False
    )

    response = client.get("/monitoring/drift")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "insufficient_data"
    assert result["required_records"] == 1000
    assert result["available_records"] == 5

def test_drift_monitoring_reference_missing_features(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    monitoring_dir = tmp_path / "monitoring"
    monitoring_dir.mkdir()

    rng = np.random.default_rng(42)

    # Create reference dataset missing V14
    incomplete_features = [
        feature for feature in feature_names if feature != "V14"
    ]

    reference_data = pd.DataFrame(
        rng.normal(size=(2000, len(incomplete_features))),
        columns=incomplete_features
    )

    reference_data.to_csv(
        monitoring_dir / "reference_data.csv",
        index=False
    )

    # Create valid production log
    production_data = pd.DataFrame(
        rng.normal(size=(1000, len(feature_names))),
        columns=feature_names
    )

    production_data.to_csv(
        monitoring_dir / "prediction_logs.csv",
        index=False
    )

    response = client.get("/monitoring/drift")

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "Reference dataset has missing features."
    )

def test_drift_monitoring_production_missing_features(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    monitoring_dir = tmp_path / "monitoring"
    monitoring_dir.mkdir()

    rng = np.random.default_rng(42)

    # Create valid reference dataset
    reference_data = pd.DataFrame(
        rng.normal(size=(2000, len(feature_names))),
        columns=feature_names
    )

    reference_data.to_csv(
        monitoring_dir / "reference_data.csv",
        index=False
    )

    # Create production log missing V14
    incomplete_features = [
        feature for feature in feature_names if feature != "V14"
    ]

    production_data = pd.DataFrame(
        rng.normal(size=(1000, len(incomplete_features))),
        columns=incomplete_features
    )

    production_data.to_csv(
        monitoring_dir / "prediction_logs.csv",
        index=False
    )

    response = client.get("/monitoring/drift")

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "Production logs have missing transaction features."
    )

def test_drift_monitoring_success(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    monitoring_dir = tmp_path / "monitoring"
    monitoring_dir.mkdir()

    rng = np.random.default_rng(42)

    # Create reference dataset with 2,000 transactions
    reference_data = pd.DataFrame(
        rng.normal(size=(2000, len(feature_names))),
        columns=feature_names
    )

    # Make Time and Amount more realistic
    reference_data["Time"] = rng.uniform(0, 172800, size=2000)
    reference_data["Amount"] = rng.gamma(2, 50, size=2000)

    reference_data.to_csv(
        monitoring_dir / "reference_data.csv",
        index=False
    )

    # Create 1,000 complete production transactions
    production_data = pd.DataFrame(
        rng.normal(size=(1000, len(feature_names))),
        columns=feature_names
    )

    production_data["Time"] = rng.uniform(0, 172800, size=1000)
    production_data["Amount"] = rng.gamma(2, 50, size=1000)

    production_data.to_csv(
        monitoring_dir / "prediction_logs.csv",
        index=False
    )

    response = client.get("/monitoring/drift")

    assert response.status_code == 200

    result = response.json()

    # Verify response structure
    assert result["status"] == "success"

    assert result["monitoring_window"]["required_records"] == 1000
    assert result["monitoring_window"]["records_analyzed"] == 1000

    # Verify summary
    assert "summary" in result
    assert result["summary"]["total_features"] == 30
    assert "overall_drift_status" in result["summary"]

    # Verify feature-level drift report
    assert "features" in result
    assert len(result["features"]) == 30

    # Verify individual feature report structure
    first_feature = result["features"][0]

    assert "feature" in first_feature
    assert "ks_statistic" in first_feature
    assert "p_value" in first_feature
    assert "adjusted_p_value" in first_feature
    assert "psi_score" in first_feature
    assert "psi_status" in first_feature
    assert "drift_detected" in first_feature

# ============================================================
# SHAP EXPLAINABILITY API TESTS
# ============================================================

def test_explain_legitimate_transaction(valid_transaction):

    response = client.post(
        "/explain",
        json=valid_transaction
    )

    assert response.status_code == 200

    result = response.json()

    # Verify prediction fields
    assert result["predicted_class"] == 0
    assert result["prediction"] == "Legitimate"
    assert result["risk_category"] == "Low"

    # Verify SHAP explanation fields
    assert "base_value" in result
    assert "top_contributing_features" in result
    assert "features_increasing_fraud_probability" in result
    assert "features_decreasing_fraud_probability" in result

    assert len(result["top_contributing_features"]) == 10

    # Verify every contribution has the required fields
    for feature in result["top_contributing_features"]:
        assert "feature" in feature
        assert "shap_value" in feature
        assert np.isfinite(feature["shap_value"])

    print("Legitimate transaction SHAP test passed!")

def test_explain_fraudulent_transaction():

    transaction = {
        "Time": 74159.0,
        "V1": -1.5488,
        "V2": 1.8087,
        "V3": -0.9535,
        "V4": 2.2131,
        "V5": -2.0157,
        "V6": -0.9135,
        "V7": -2.3560,
        "V8": 1.1972,
        "V9": -1.6784,
        "V10": -3.5387,
        "V11": 3.1021,
        "V12": -3.9934,
        "V13": -1.9374,
        "V14": -3.8229,
        "V15": 0.8310,
        "V16": -2.4754,
        "V17": -5.2119,
        "V18": -0.4139,
        "V19": 0.9333,
        "V20": 0.3908,
        "V21": 0.8551,
        "V22": 0.7747,
        "V23": 0.0590,
        "V24": 0.3432,
        "V25": -0.4689,
        "V26": -0.2783,
        "V27": 0.6259,
        "V28": 0.3956,
        "Amount": 76.94
    }

    response = client.post(
        "/explain",
        json=transaction
    )

    assert response.status_code == 200

    result = response.json()

    # Verify fraud prediction
    assert result["predicted_class"] == 1
    assert result["prediction"] == "Fraud"
    assert result["risk_category"] == "High"

    assert result["fraud_probability"] >= result["threshold"]

    # Verify SHAP explanation
    assert len(result["top_contributing_features"]) == 10

    assert len(
        result["features_increasing_fraud_probability"]
    ) > 0

    assert len(
        result["features_decreasing_fraud_probability"]
    ) > 0

    print("Fraudulent transaction SHAP test passed!")

def test_explain_endpoint_shap_unavailable(monkeypatch):

    # Simulate SHAP initialization failure
    monkeypatch.setattr(main, "explainer", None)

    response = client.post(
        "/explain",
        json={
            "Time": 0.0,
            "V1": 0.0,
            "V2": 0.0,
            "V3": 0.0,
            "V4": 0.0,
            "V5": 0.0,
            "V6": 0.0,
            "V7": 0.0,
            "V8": 0.0,
            "V9": 0.0,
            "V10": 0.0,
            "V11": 0.0,
            "V12": 0.0,
            "V13": 0.0,
            "V14": 0.0,
            "V15": 0.0,
            "V16": 0.0,
            "V17": 0.0,
            "V18": 0.0,
            "V19": 0.0,
            "V20": 0.0,
            "V21": 0.0,
            "V22": 0.0,
            "V23": 0.0,
            "V24": 0.0,
            "V25": 0.0,
            "V26": 0.0,
            "V27": 0.0,
            "V28": 0.0,
            "Amount": 0.0
        }
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "SHAP explanation service is unavailable."
    )

    print("SHAP unavailable handling test passed!")

def test_explain_invalid_transaction(valid_transaction):

    valid_transaction["Amount"] = -100

    response = client.post(
        "/explain",
        json=valid_transaction
    )

    assert response.status_code == 422

    print("SHAP endpoint input validation test passed!")
