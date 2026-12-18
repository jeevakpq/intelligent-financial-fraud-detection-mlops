
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "x_test_demo.csv"


# --------------------------------------------------
# 2. Load and clean the original dataset
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

duplicate_count = int(df.duplicated().sum())

df_clean = df.drop_duplicates().copy()

print(f"Original rows: {len(df):,}")
print(f"Duplicates removed: {duplicate_count:,}")
print(f"Cleaned rows: {len(df_clean):,}")


# --------------------------------------------------
# 3. Separate features and target
# --------------------------------------------------

X = df_clean.drop(columns="Class")
y = df_clean["Class"].astype("int8")


# --------------------------------------------------
# 4. Reconstruct the original test split
# --------------------------------------------------

X_development, X_test, y_development, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42,
)


# --------------------------------------------------
# 5. Validate reconstructed test data
# --------------------------------------------------

assert len(X_test) == 56746
assert X_test.shape[1] == 30
assert "Class" not in X_test.columns

print("\nTest dataset reconstructed successfully.")
print(f"Test rows: {len(X_test):,}")
print(f"Test features: {X_test.shape[1]}")
print(f"Actual fraud count (validation only): {int(y_test.sum())}")


# --------------------------------------------------
# 6. Save features only (exclude target labels)
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

X_test.to_csv(OUTPUT_PATH, index=False)

print("\nDemo dataset saved successfully.")
print(f"Location: {OUTPUT_PATH}")
