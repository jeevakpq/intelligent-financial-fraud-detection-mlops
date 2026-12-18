
import streamlit as st
import requests
import pandas as pd
from pathlib import Path
import plotly.express as px

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Intelligent Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# 2. APPLICATION CONFIGURATION
# --------------------------------------------------

# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

try:
    API_BASE_URL = st.secrets["API_BASE_URL"]
except (FileNotFoundError, KeyError):
    API_BASE_URL = "http://localhost:8000"

API_BASE_URL = API_BASE_URL.rstrip("/")

DEMO_DATA_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "demo_transactions.csv"
)

EXPECTED_FEATURES = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]


# --------------------------------------------------
# 3. BACKEND CONNECTION
# --------------------------------------------------

def check_backend_connection():

    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=5
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.RequestException:
        return None


# --------------------------------------------------
# 4. LOAD DEMO DATASET
# --------------------------------------------------

@st.cache_data
def load_demo_data():

    if not DEMO_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Demo dataset not found: {DEMO_DATA_PATH}"
        )

    df = pd.read_csv(DEMO_DATA_PATH)

    missing_features = [
        feature
        for feature in EXPECTED_FEATURES
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    if len(df) == 0:
        raise ValueError("Demo dataset is empty.")

    return df[EXPECTED_FEATURES]


# --------------------------------------------------
# 5. SEND TRANSACTION TO FASTAPI
# --------------------------------------------------

def predict_transaction(transaction_data):

    try:

        response = requests.post(
            f"{API_BASE_URL}/predict",
            json=transaction_data,
            timeout=15
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.Timeout:

        st.error("Prediction request timed out.")
        return None

    except requests.exceptions.HTTPError as error:

        detail = error.response.text if error.response else str(error)

        st.error(f"API error: {detail}")
        return None

    except requests.exceptions.RequestException as error:

        st.error(f"Could not connect to FastAPI: {error}")
        return None

    except ValueError:

        st.error("The API returned an invalid JSON response.")
        return None


# --------------------------------------------------
# SHAP EXPLAINABILITY API
# --------------------------------------------------

def explain_transaction(transaction_data):

    try:

        response = requests.post(
            f"{API_BASE_URL}/explain",
            json=transaction_data,
            timeout=30
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.Timeout:

        st.error("SHAP explanation request timed out.")
        return None

    except requests.exceptions.HTTPError as error:

        detail = error.response.text if error.response else str(error)

        st.error(f"Explainability API error: {detail}")
        return None

    except requests.exceptions.RequestException as error:

        st.error(f"Could not connect to FastAPI: {error}")
        return None

    except ValueError:

        st.error("The API returned invalid JSON.")
        return None

def get_monitoring_summary():
    try:
        response = requests.get(
            f"{API_BASE_URL}/monitoring/summary",
            timeout=15
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.Timeout:
        st.error("Monitoring summary request timed out.")
        return None

    except requests.exceptions.HTTPError as error:
        detail = error.response.text if error.response else str(error)
        st.error(f"Monitoring summary API error: {detail}")
        return None

    except requests.exceptions.RequestException as error:
        st.error(f"Could not connect to monitoring API: {error}")
        return None

    except ValueError:
        st.error("Monitoring API returned invalid JSON.")
        return None


def get_drift_status():
    try:
        response = requests.get(
            f"{API_BASE_URL}/monitoring/drift",
            timeout=30
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.Timeout:
        st.error("Data drift analysis request timed out.")
        return None

    except requests.exceptions.HTTPError as error:
        detail = error.response.text if error.response else str(error)
        st.error(f"Data drift API error: {detail}")
        return None

    except requests.exceptions.RequestException as error:
        st.error(f"Could not connect to drift API: {error}")
        return None

    except ValueError:
        st.error("Drift API returned invalid JSON.")
        return None

# --------------------------------------------------
# 6. CUSTOM CSS
# --------------------------------------------------

st.markdown(
    """
    <style>

    .main-title {
        font-size: 32px;
        font-weight: 700;
        color: #2563EB;
    }

    .subtitle {
        font-size: 16px;
        color: #64748B;
    }

    .section-title {
        font-size: 22px;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# 7. SIDEBAR
# --------------------------------------------------

st.sidebar.title("🛡️ Fraud Detection")

st.sidebar.caption(
    "Intelligent Financial Fraud Detection"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Transaction Prediction",
        "Explainability",
        "Monitoring"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "AI/ML Powered Fraud Detection System"
)


# --------------------------------------------------
# 8. MAIN APPLICATION HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">'
    'Intelligent Financial Fraud Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Fraud Detection and Risk Scoring'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# 9. BACKEND STATUS
# --------------------------------------------------

backend_status = check_backend_connection()

backend_connected = (
    backend_status is not None
    and backend_status.get("status") == "healthy"
    and backend_status.get("model_loaded") is True
)

if backend_connected:

    st.success(
        "Backend Connected — ML Model Loaded Successfully"
    )

elif backend_status:

    st.warning(
        "Backend is responding, but model health needs attention."
    )

else:

    st.error(
        "Backend Unavailable. Please check the FastAPI Docker container."
    )


# --------------------------------------------------
# 10. DASHBOARD OVERVIEW
# --------------------------------------------------

st.subheader("System Overview")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        label="ML Model",
        value="XGBoost"
    )

with col2:

    st.metric(
        label="Explainability",
        value="SHAP"
    )

with col3:

    st.metric(
        label="Backend",
        value="FastAPI"
    )


st.divider()


# --------------------------------------------------
# 11. PAGE NAVIGATION
# --------------------------------------------------

if page == "Dashboard":

    st.subheader("Welcome to Fraud Detection Dashboard")

    st.write(
        """
        This application detects potentially fraudulent financial
        transactions using a trained XGBoost classification model.

        **Core capabilities:**

        - Transaction fraud prediction
        - Fraud probability estimation
        - Low, Medium and High risk classification
        - SHAP-based prediction explanations
        - Model performance and data drift monitoring
        """
    )


# --------------------------------------------------
# 12. TRANSACTION PREDICTION
# --------------------------------------------------

elif page == "Transaction Prediction":

    st.subheader("Transaction Fraud Prediction")

    st.write(
        """
        Select a transaction from the reconstructed test dataset.
        The transaction will be sent to the FastAPI backend for
        fraud prediction.
        """
    )

    st.info(
        "Demo mode: Transactions are selected from the held-out "
        "test dataset. Actual fraud labels are not exposed."
    )

    if not backend_connected:

        st.warning(
            "Start the FastAPI backend before requesting predictions."
        )

    else:

        try:

            # Load demo transactions
            demo_df = load_demo_data()

            st.success(
                f"Demo dataset loaded: {len(demo_df):,} transactions"
            )

            st.divider()

            # Transaction selection
            selected_transaction = st.number_input(
                "Select Transaction Number",
                min_value=1,
                max_value=len(demo_df),
                value=1,
                step=1
            )
            # Clear previous prediction when transaction selection changes
            if st.session_state.get("last_transaction_id") != selected_transaction:

                st.session_state.pop("last_prediction", None)
                st.session_state.pop("last_transaction_id", None)

            # Retrieve selected transaction
            transaction = demo_df.iloc[
                int(selected_transaction) - 1
            ]

            transaction_data = transaction.to_dict()

            st.subheader("Transaction Details")

            st.write(
                f"Selected Transaction: #{selected_transaction}"
            )

            detail_col1, detail_col2 = st.columns(2)

            with detail_col1:

                st.metric(
                    "Transaction Amount",
                    f"{transaction_data['Amount']:.2f}"
                )

            with detail_col2:

                st.metric(
                    "Transaction Time",
                    f"{transaction_data['Time']:.0f} seconds"
                )

            with st.expander("View all 30 model input features"):

                feature_df = pd.DataFrame(
                    transaction_data.items(),
                    columns=["Feature", "Value"]
                )

                st.dataframe(
                    feature_df,
                    use_container_width=True,
                    hide_index=True
                )

            st.divider()

            # Submit transaction
            if st.button(
                "Predict Transaction",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Analyzing transaction using XGBoost..."
                ):

                    prediction_result = predict_transaction(
                        transaction_data
                    )

                if prediction_result is not None:

                    required_fields = [
                        "fraud_probability",
                        "threshold",
                        "predicted_class",
                        "prediction",
                        "risk_category"
                    ]

                    missing_fields = [
                        field
                        for field in required_fields
                        if field not in prediction_result
                    ]

                    if missing_fields:

                        st.error(
                            f"Invalid API response. Missing fields: "
                            f"{missing_fields}"
                        )

                    else:

                        st.session_state["last_prediction"] = (
                            prediction_result
                        )

                        st.session_state["last_transaction_id"] = (
                            selected_transaction
                        )

            # Display latest prediction
            if "last_prediction" in st.session_state:

                result = st.session_state["last_prediction"]

                st.divider()

                st.subheader("Prediction Results")

                probability = float(
                    result["fraud_probability"]
                )

                if not 0 <= probability <= 1:

                    st.error(
                        "The API returned an invalid probability."
                    )

                else:

                    result_col1, result_col2, result_col3 = (
                        st.columns(3)
                    )

                    with result_col1:

                        st.metric(
                            "Fraud Probability",
                            f"{probability:.2%}"
                        )

                    with result_col2:

                        st.metric(
                            "Prediction",
                            result["prediction"]
                        )

                    with result_col3:

                        st.metric(
                            "Risk Category",
                            result["risk_category"]
                        )

                    # Fraud probability visualization
                    st.write("Fraud Probability Score")

                    st.progress(probability)

                    st.caption(
                        f"Classification threshold: "
                        f"{float(result['threshold']):.4f}"
                    )

                    # Result status
                    if result["predicted_class"] == 1:

                        st.error(
                            "⚠️ Potential Fraudulent Transaction Detected"
                        )

                    elif result["predicted_class"] == 0:

                        st.success(
                            "✅ Transaction Classified as Legitimate"
                        )

                    else:

                        st.error(
                            "Unexpected classification returned by API."
                        )

                    st.caption(
                        f"Results for demo transaction "
                        f"#{st.session_state['last_transaction_id']}"
                    )

        except (FileNotFoundError, ValueError) as error:

            st.error(str(error))

        except Exception as error:

            st.error(
                f"Unexpected error while loading demo transactions: "
                f"{error}"
            )



# --------------------------------------------------
# 13. SHAP EXPLAINABILITY
# --------------------------------------------------

elif page == "Explainability":

    st.subheader("SHAP Model Explainability")

    st.write(
        """
        Understand how individual transaction features influence
        the XGBoost fraud prediction using SHAP values.
        """
    )

    if not backend_connected:

        st.warning(
            "Start the FastAPI backend before requesting explanations."
        )

    else:

        try:

            # Load demo dataset
            demo_df = load_demo_data()

            st.success(
                f"Demo dataset loaded: {len(demo_df):,} transactions"
            )

            st.divider()

            # Select transaction
            selected_transaction = st.number_input(
                "Select Transaction Number for Explanation",
                min_value=1,
                max_value=len(demo_df),
                value=1,
                step=1,
                key="explain_transaction_number"
            )
            # Clear previous explanation when transaction selection changes
            if st.session_state.get("explained_transaction_id") != selected_transaction:

                st.session_state.pop("last_explanation", None)
                st.session_state.pop("explained_transaction_id", None)

            transaction = demo_df.iloc[
                int(selected_transaction) - 1
            ]

            transaction_data = transaction.to_dict()

            # Transaction details
            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Transaction Amount",
                    f"{transaction_data['Amount']:.2f}"
                )

            with col2:

                st.metric(
                    "Transaction Time",
                    f"{transaction_data['Time']:.0f} seconds"
                )

            st.divider()

            # Request explanation
            if st.button(
                "Generate SHAP Explanation",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Calculating SHAP feature contributions..."
                ):

                    explanation = explain_transaction(
                        transaction_data
                    )

                if explanation is not None:

                    st.session_state["last_explanation"] = explanation

                    st.session_state["explained_transaction_id"] = (
                        selected_transaction
                    )

            # Display explanation
            if "last_explanation" in st.session_state:

                result = st.session_state["last_explanation"]

                # Validate response
                required_fields = [
                    "fraud_probability",
                    "threshold",
                    "predicted_class",
                    "prediction",
                    "risk_category",
                    "base_value",
                    "top_contributing_features",
                    "features_increasing_fraud_probability",
                    "features_decreasing_fraud_probability"
                ]

                missing_fields = [
                    field
                    for field in required_fields
                    if field not in result
                ]

                if missing_fields:

                    st.error(
                        f"Invalid explanation response. "
                        f"Missing fields: {missing_fields}"
                    )

                else:

                    st.divider()

                    st.subheader("Prediction Summary")

                    probability = float(
                        result["fraud_probability"]
                    )

                    if not 0 <= probability <= 1:

                        st.error("Invalid fraud probability returned.")

                    else:

                        col1, col2, col3 = st.columns(3)

                        with col1:

                            st.metric(
                                "Fraud Probability",
                                f"{probability:.2%}"
                            )

                        with col2:

                            st.metric(
                                "Prediction",
                                result["prediction"]
                            )

                        with col3:

                            st.metric(
                                "Risk Category",
                                result["risk_category"]
                            )

                        st.caption(
                            f"Classification threshold: "
                            f"{float(result['threshold']):.4f}"
                        )

                        if result["predicted_class"] == 1:

                            st.error(
                                "Potential Fraudulent Transaction"
                            )

                        elif result["predicted_class"] == 0:

                            st.success(
                                "Transaction Classified as Legitimate"
                            )

                        st.divider()

                        # Base value
                        st.subheader("SHAP Base Value")

                        st.metric(
                            "Expected Model Output",
                            f"{float(result['base_value']):.6f}"
                        )

                        st.caption(
                            "The base value represents the expected "
                            "model output over the SHAP background data."
                        )

                        st.divider()

                        # Top contributing features
                        st.subheader("Top 10 Contributing Features")

                        top_features = pd.DataFrame(
                            result["top_contributing_features"]
                        )

                        if (
                            not top_features.empty
                            and {"feature", "shap_value"}.issubset(
                                top_features.columns
                            )
                        ):

                            fig = px.bar(
                                top_features,
                                x="shap_value",
                                y="feature",
                                orientation="h",
                                title="Top 10 SHAP Feature Contributions",
                                text="shap_value"
                            )

                            fig.update_layout(
                                height=450,
                                width=900,
                                autosize=False,
                                dragmode=False,
                                margin=dict(l=40, r=40, t=60, b=40)
                            )

                            fig.update_xaxes(fixedrange=True)
                            fig.update_yaxes(fixedrange=True)

                            st.plotly_chart(
                                fig,
                                use_container_width=False,
                                config={
                                    "displayModeBar": False,
                                    "scrollZoom": False,
                                    "responsive": False,
                                    "doubleClick": False
                                },
                                key="shap_feature_contribution_chart"
                            )

                            st.dataframe(
                                top_features,
                                use_container_width=True,
                                hide_index=True
                            )

                        else:

                            st.info("No feature contributions available.")

                        st.divider()

                        # Features increasing fraud probability
                        st.subheader(
                            "Features Increasing Fraud Probability"
                        )

                        increasing = pd.DataFrame(
                            result[
                                "features_increasing_fraud_probability"
                            ]
                        )

                        if not increasing.empty:

                            st.dataframe(
                                increasing,
                                use_container_width=True,
                                hide_index=True
                            )

                        else:

                            st.info(
                                "No positive SHAP contributions."
                            )

                        st.divider()

                        # Features decreasing fraud probability
                        st.subheader(
                            "Features Decreasing Fraud Probability"
                        )

                        decreasing = pd.DataFrame(
                            result[
                                "features_decreasing_fraud_probability"
                            ]
                        )

                        if not decreasing.empty:

                            st.dataframe(
                                decreasing,
                                use_container_width=True,
                                hide_index=True
                            )

                        else:

                            st.info(
                                "No negative SHAP contributions."
                            )

                        st.caption(
                            f"Explanation for demo transaction "
                            f"#{st.session_state['explained_transaction_id']}"
                        )

                        st.info(
                            """
                            SHAP values explain how model features
                            contribute to the prediction. Positive values
                            push the model output towards fraud, while
                            negative values push it away from fraud.

                            V1–V28 are anonymized PCA components.
                            Their individual business meanings are not
                            available in this dataset.
                            """
                        )

        except (FileNotFoundError, ValueError) as error:

            st.error(str(error))

        except Exception as error:

            st.error(
                f"Unexpected explainability error: {error}"
            )



# --------------------------------------------------
# 14. MONITORING
# --------------------------------------------------


elif page == "Monitoring":

    st.subheader("Model Monitoring Dashboard")

    st.write("""
    Monitor transaction predictions, fraud detection statistics,
    risk distribution, model inference latency and data drift.
    """)

    if not backend_connected:
        st.warning("Start the FastAPI backend before accessing monitoring.")

    else:
        # Monitoring refresh control
        if st.button("🔄 Refresh Monitoring Data", type="primary"):
            st.rerun()

            # Retrieve latest monitoring information
        with st.spinner("Loading monitoring data..."):
            summary = get_monitoring_summary()
            drift = get_drift_status()

        if summary is not None:

            st.divider()
            st.subheader("Transaction Monitoring")

            # Row 1: Main transaction metrics
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Total Predictions",
                    f"{summary['total_predictions']:,}"
                )

            with col2:
                st.metric(
                    "Fraud Predictions",
                    f"{summary['fraud_predictions']:,}"
                )

            with col3:
                st.metric(
                    "Legitimate Predictions",
                    f"{summary['legitimate_predictions']:,}"
                )

            st.divider()
            st.subheader("Risk Distribution")

            # Row 2: Risk category metrics
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Low Risk", summary["low_risk"])

            with col2:
                st.metric("Medium Risk", summary["medium_risk"])

            with col3:
                st.metric("High Risk", summary["high_risk"])

            # Risk distribution chart
            risk_data = pd.DataFrame({
                "Risk Category": ["Low Risk", "Medium Risk", "High Risk"],
                "Transactions": [
                    summary["low_risk"],
                    summary["medium_risk"],
                    summary["high_risk"]
                ]
            })

            fig = px.bar(
                risk_data,
                x="Risk Category",
                y="Transactions",
                text="Transactions",
                title="Transaction Risk Distribution"
            )

            fig.update_layout(
                height=350,
                autosize=False,
                width=900,
                dragmode=False,
                margin=dict(l=40, r=40, t=60, b=40)
            )

            fig.update_xaxes(fixedrange=True)
            fig.update_yaxes(fixedrange=True)

            st.plotly_chart(
                fig,
                use_container_width=False,
                config={
                    "displayModeBar": False,
                    "scrollZoom": False,
                    "responsive": False,
                    "doubleClick": False
                },
                key="risk_distribution_chart"
            )

            st.divider()
            st.subheader("Prediction Performance")

            # Prediction probability and latency
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Average Fraud Probability",
                    f"{summary['average_fraud_probability']:.2%}"
                )

            with col2:
                st.metric(
                    "Average Latency",
                    f"{summary['average_prediction_latency_ms']:.2f} ms"
                )

            with col3:
                st.metric(
                    "Maximum Latency",
                    f"{summary['maximum_prediction_latency_ms']:.2f} ms"
                )

            # Additional latency information
            st.caption(
                f"Minimum prediction latency: "
                f"{summary['minimum_prediction_latency_ms']:.2f} ms"
            )

        else:
            st.warning("Monitoring summary is currently unavailable.")

        # Data drift monitoring
        st.divider()
        st.subheader("Data Drift Monitoring")

        if drift is not None:

            if drift.get("status") == "insufficient_data":

                st.warning("Insufficient Production Data")

                st.write(drift.get("message", "Not enough records for drift analysis."))

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Required Records",
                        f"{drift['required_records']:,}"
                    )

                with col2:
                    st.metric(
                        "Available Records",
                        f"{drift['available_records']:,}"
                    )

                with col3:
                    remaining = max(
                        drift["required_records"] - drift["available_records"],
                        0
                    )

                    st.metric(
                        "Additional Records Needed",
                        f"{remaining:,}"
                    )

                st.info("""
                Data drift analysis will become available after the backend
                collects at least 1,000 complete production transactions.
                """)


            elif drift.get("status") == "success":

                st.success("Data drift analysis completed.")

                # 1. Monitoring window
                monitoring_window = drift.get("monitoring_window", {})

                st.subheader("Monitoring Window")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Required Records",
                        f"{monitoring_window.get('required_records', 0):,}"
                    )

                with col2:
                    st.metric(
                        "Records Analyzed",
                        f"{monitoring_window.get('records_analyzed', 0):,}"
                    )

                # 2. Overall drift summary
                drift_summary = drift.get("summary", {})

                st.divider()
                st.subheader("Overall Drift Summary")

                overall_status = drift_summary.get(
                    "overall_drift_status", "Unknown"
                )

                if overall_status == "DRIFT DETECTED":
                    st.error("⚠️ Data Drift Detected")
                elif overall_status == "STABLE":
                    st.success("✅ Data Distribution Stable")
                else:
                    st.warning(f"Drift status: {overall_status}")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Total Features",
                        drift_summary.get("total_features", 0)
                    )

                with col2:
                    st.metric(
                        "Stable Features",
                        drift_summary.get("stable_features", 0)
                    )

                with col3:
                    st.metric(
                        "KS Drift Detected",
                        drift_summary.get("ks_drift_count", 0)
                    )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Moderate Shifts",
                        drift_summary.get("moderate_shifts", 0)
                    )

                with col2:
                    st.metric(
                        "Significant Shifts",
                        drift_summary.get("significant_shifts", 0)
                    )

                with col3:
                    st.metric(
                        "Combined Drift Detected",
                        drift_summary.get("combined_drift_count", 0)
                    )

                # 3. Feature-level drift report
                st.divider()
                st.subheader("Feature-Level Drift Analysis")

                features = pd.DataFrame(drift.get("features", []))

                required_columns = [
                    "feature",
                    "ks_statistic",
                    "p_value",
                    "adjusted_p_value",
                    "ks_drift_detected",
                    "psi_score",
                    "psi_status",
                    "drift_detected"
                ]

                if (
                    not features.empty
                    and set(required_columns).issubset(features.columns)
                ):

                    # Display feature-level results
                    st.dataframe(
                        features[required_columns],
                        use_container_width=True,
                        hide_index=True
                    )

                    # 4. PSI visualization
                    st.divider()
                    st.subheader("Population Stability Index (PSI)")

                    psi_chart_data = features.sort_values(
                        by="psi_score",
                        ascending=True
                    )

                    fig = px.bar(
                        psi_chart_data,
                        x="psi_score",
                        y="feature",
                        orientation="h",
                        color="psi_status",
                        text="psi_score",
                        title="Feature-Level PSI Scores"
                    )

                    fig.update_layout(
                        height=650,
                        autosize=True,
                        dragmode=False,
                        margin=dict(l=40, r=40, t=60, b=40)
                    )

                    fig.update_xaxes(fixedrange=True)
                    fig.update_yaxes(fixedrange=True)

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                        config={
                            "displayModeBar": False,
                            "scrollZoom": False,
                            "doubleClick": False
                        },
                        key="feature_psi_chart"
                    )

                    # 5. Features where drift was detected
                    st.divider()
                    st.subheader("Features with Detected Drift")

                    drifted_features = features[
                        features["drift_detected"].eq(True)
                    ]

                    if not drifted_features.empty:

                        st.warning(
                            f"Drift detected in "
                            f"{len(drifted_features)} features."
                        )

                        st.dataframe(
                            drifted_features,
                            use_container_width=True,
                            hide_index=True
                        )

                    else:
                        st.success(
                            "No feature-level drift detected."
                        )

                else:
                    st.warning(
                        "Feature-level drift results are unavailable "
                        "or have an unexpected response structure."
                    )

            else:
                st.warning(
                    f"Drift analysis status: {drift.get('status', 'Unknown')}"
                )

        else:
            st.warning("Data drift information is currently unavailable.")
