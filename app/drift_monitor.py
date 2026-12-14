import numpy as np
import pandas as pd

from scipy.stats import ks_2samp

# KS test significance level
KS_ALPHA = 0.05

# PSI thresholds
PSI_STABLE_THRESHOLD = 0.10
PSI_MODERATE_THRESHOLD = 0.25

# PSI smoothing value
PSI_EPSILON = 1e-6

# Default number of PSI bins
PSI_BINS = 10

def classify_psi(psi_score):

    if psi_score < PSI_STABLE_THRESHOLD:
        return "Stable"

    elif psi_score < PSI_MODERATE_THRESHOLD:
        return "Moderate Shift"

    else:
        return "Significant Shift"


def calculate_psi(reference, production, bins=PSI_BINS):

    # Convert inputs into numeric Pandas Series
    reference = pd.to_numeric(
        pd.Series(reference), errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna()

    production = pd.to_numeric(
        pd.Series(production), errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna()

    # Validate observations
    if reference.empty:
        raise ValueError("Reference data contains no valid observations.")

    if production.empty:
        raise ValueError("Production data contains no valid observations.")

    if bins < 2:
        raise ValueError("Number of PSI bins must be at least 2.")

    # Handle constant reference feature
    if reference.nunique() == 1:

        reference_value = reference.iloc[0]

        if production.nunique() == 1 and production.iloc[0] == reference_value:
            return 0.0

        # Use two bins to detect values different from the reference constant
        reference_counts = np.array([
            len(reference), 0
        ], dtype=float)

        production_counts = np.array([
            (production == reference_value).sum(),
            (production != reference_value).sum()
        ], dtype=float)

    else:

        # Create quantile boundaries from reference data
        _, bin_edges = pd.qcut(
            reference,
            q=bins,
            retbins=True,
            duplicates="drop"
        )

        # Extend boundaries to include all production values
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        # Assign both datasets using identical boundaries
        reference_binned = pd.cut(
            reference,
            bins=bin_edges,
            include_lowest=True
        )

        production_binned = pd.cut(
            production,
            bins=bin_edges,
            include_lowest=True
        )

        reference_counts = (
            reference_binned.value_counts(sort=False).values.astype(float)
        )

        production_counts = (
            production_binned.value_counts(sort=False).values.astype(float)
        )

    # Convert counts into proportions
    expected = reference_counts / reference_counts.sum()
    actual = production_counts / production_counts.sum()

    # Apply epsilon smoothing
    expected = expected + PSI_EPSILON
    actual = actual + PSI_EPSILON

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    # Calculate PSI
    psi_score = np.sum(
        (actual - expected) * np.log(actual / expected)
    )

    return float(psi_score)



def calculate_ks_drift(reference_data, production_data):

    # Validate and clean input datasets
    reference_clean, production_clean = validate_drift_inputs(
        reference_data,
        production_data
    )

    ks_results = []

    # Perform KS test for every feature
    for feature in reference_clean.columns:

        reference_values = reference_clean[feature]
        production_values = production_clean[feature]

        ks_statistic, p_value = ks_2samp(
            reference_values,
            production_values,
            alternative="two-sided"
        )

        ks_results.append({
            "feature": feature,
            "ks_statistic": float(ks_statistic),
            "p_value": float(p_value)
        })

    # Convert results into DataFrame
    ks_report = pd.DataFrame(ks_results)

    # Benjamini-Hochberg multiple-testing correction
    m = len(ks_report)

    sorted_indices = np.argsort(ks_report["p_value"].values)

    sorted_p_values = ks_report["p_value"].values[sorted_indices]

    adjusted_sorted = (
        sorted_p_values * m / np.arange(1, m + 1)
    )

    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(adjusted_sorted, 0, 1)

    adjusted_p_values = np.empty(m)

    adjusted_p_values[sorted_indices] = adjusted_sorted

    ks_report["adjusted_p_value"] = adjusted_p_values

    # Determine drift using adjusted p-values
    ks_report["drift_detected"] = (
        ks_report["adjusted_p_value"] < KS_ALPHA
    )

    # Sort by adjusted p-value
    ks_report = ks_report.sort_values(
        by="adjusted_p_value"
    ).reset_index(drop=True)

    return ks_report


# reusable validation function

def validate_drift_inputs(reference_data, production_data):

    # 1. Check whether both inputs are DataFrames
    if not isinstance(reference_data, pd.DataFrame):
        raise TypeError("Reference data must be a Pandas DataFrame.")

    if not isinstance(production_data, pd.DataFrame):
        raise TypeError("Production data must be a Pandas DataFrame.")

    # 2. Check whether datasets are empty
    if reference_data.empty:
        raise ValueError("Reference dataset is empty.")

    if production_data.empty:
        raise ValueError("Production dataset is empty.")

    # 3. Check whether feature columns match
    if set(reference_data.columns) != set(production_data.columns):

        missing_features = set(reference_data.columns) - set(production_data.columns)
        extra_features = set(production_data.columns) - set(reference_data.columns)

        raise ValueError(
            f"Feature mismatch. "
            f"Missing features: {missing_features}. "
            f"Extra features: {extra_features}."
        )

    # 4. Check whether feature order matches
    if list(reference_data.columns) != list(production_data.columns):
        raise ValueError("Reference and production feature order does not match.")

    # 5. Convert features to numeric and remove invalid values
    reference_clean = reference_data.copy()
    production_clean = production_data.copy()

    for feature in reference_data.columns:

        reference_clean[feature] = pd.to_numeric(
            reference_clean[feature],
            errors="coerce"
        )

        production_clean[feature] = pd.to_numeric(
            production_clean[feature],
            errors="coerce"
        )

        reference_clean[feature] = reference_clean[feature].replace(
            [np.inf, -np.inf], np.nan
        )

        production_clean[feature] = production_clean[feature].replace(
            [np.inf, -np.inf], np.nan
        )

        reference_clean[feature] = reference_clean[feature].dropna()
        production_clean[feature] = production_clean[feature].dropna()

        # 6. Ensure each feature has valid observations
        if reference_clean[feature].empty:
            raise ValueError(
                f"Reference feature '{feature}' has no valid numeric observations."
            )

        if production_clean[feature].empty:
            raise ValueError(
                f"Production feature '{feature}' has no valid numeric observations."
            )

    return reference_clean, production_clean



def generate_drift_report(reference_data, production_data):

    # Step 1: Validate datasets
    reference_clean, production_clean = validate_drift_inputs(
        reference_data,
        production_data
    )

    # Step 2: Calculate KS drift
    ks_report = calculate_ks_drift(
        reference_clean,
        production_clean
    )

    # Step 3: Calculate PSI for every feature
    psi_results = []

    for feature in reference_clean.columns:

        psi_score = calculate_psi(
            reference_clean[feature],
            production_clean[feature]
        )

        psi_results.append({
            "feature": feature,
            "psi_score": psi_score,
            "psi_status": classify_psi(psi_score)
        })

    psi_report = pd.DataFrame(psi_results)

    # Step 4: Combine KS and PSI reports
    drift_report = pd.merge(
        ks_report,
        psi_report,
        on="feature",
        how="inner"
    )

    # Step 5: Preserve individual KS result
    drift_report = drift_report.rename(
        columns={"drift_detected": "ks_drift_detected"}
    )

    # Step 6: Combined drift decision
    drift_report["drift_detected"] = (
        drift_report["ks_drift_detected"] |
        (drift_report["psi_status"] != "Stable")
    )

    # Step 7: Arrange report columns
    drift_report = drift_report[
        [
            "feature",
            "ks_statistic",
            "p_value",
            "adjusted_p_value",
            "ks_drift_detected",
            "psi_score",
            "psi_status",
            "drift_detected"
        ]
    ]

    # Step 8: Sort by PSI score, highest first
    drift_report = drift_report.sort_values(
        by="psi_score",
        ascending=False
    ).reset_index(drop=True)

    return drift_report


def generate_drift_summary(drift_report):

    # Validate input
    if not isinstance(drift_report, pd.DataFrame):
        raise TypeError("Drift report must be a Pandas DataFrame.")

    if drift_report.empty:
        raise ValueError("Drift report is empty.")

    required_columns = [
        "feature",
        "ks_drift_detected",
        "psi_status",
        "drift_detected"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in drift_report.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Calculate feature counts
    total_features = len(drift_report)

    stable_features = (
        drift_report["psi_status"] == "Stable"
    ).sum()

    moderate_shifts = (
        drift_report["psi_status"] == "Moderate Shift"
    ).sum()

    significant_shifts = (
        drift_report["psi_status"] == "Significant Shift"
    ).sum()

    ks_drift_count = (
        drift_report["ks_drift_detected"]
    ).sum()

    combined_drift_count = (
        drift_report["drift_detected"]
    ).sum()

    # Determine overall drift status
    overall_status = (
        "DRIFT DETECTED"
        if combined_drift_count > 0
        else "STABLE"
    )

    # Create summary
    summary = {
        "total_features": int(total_features),
        "stable_features": int(stable_features),
        "moderate_shifts": int(moderate_shifts),
        "significant_shifts": int(significant_shifts),
        "ks_drift_count": int(ks_drift_count),
        "combined_drift_count": int(combined_drift_count),
        "overall_drift_status": overall_status
    }

    return summary

