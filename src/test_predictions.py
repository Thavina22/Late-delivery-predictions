import os
import sys
import pandas as pd
import joblib

# Allow importing project modules
sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from src.data_preprocessing import clean_data
from src.feature_engineering import feature_engineering


# =========================================================
# PATHS
# =========================================================

DATA_PATH = os.path.join(
    "data",
    "raw",
    "APL_Logistics.csv"
)

MODEL_PATH = os.path.join(
    "models",
    "best_model.pkl"
)

SCALER_PATH = os.path.join(
    "models",
    "scaler.pkl"
)


# =========================================================
# LOAD MODEL
# =========================================================

print("=" * 60)
print("REAL DATASET PREDICTION TEST")
print("=" * 60)

print("\nLoading model...")

model = joblib.load(
    MODEL_PATH
)

print("Model loaded successfully.")

print("\nLoading scaler...")

scaler = joblib.load(
    SCALER_PATH
)

print("Scaler loaded successfully.")


# =========================================================
# LOAD DATASET
# =========================================================

print("\nLoading dataset...")

df = pd.read_csv(
    DATA_PATH,
    encoding="latin1"
)

print(
    f"Dataset loaded: {df.shape}"
)


# =========================================================
# KEEP ORIGINAL TARGET
# =========================================================

actual_target = df[
    "Late_delivery_risk"
].copy()


# =========================================================
# DATA CLEANING
# =========================================================

df = clean_data(
    df
)


# =========================================================
# FEATURE ENGINEERING
# =========================================================

df = feature_engineering(
    df
)


# =========================================================
# SEPARATE FEATURES
# =========================================================

X = df.drop(
    "Late_delivery_risk",
    axis=1
)

y = df[
    "Late_delivery_risk"
]


# =========================================================
# ENSURE EXACT FEATURE ORDER
# =========================================================

FEATURE_NAMES = list(
    scaler.feature_names_in_
)

X = X[
    FEATURE_NAMES
]


# =========================================================
# SELECT SAMPLE ROWS
# =========================================================

sample_size = 10

X_sample = X.head(
    sample_size
)

y_sample = y.head(
    sample_size
)


# =========================================================
# SCALE SAMPLE
# =========================================================

X_sample_scaled = scaler.transform(
    X_sample
)


# =========================================================
# PREDICTION
# =========================================================

predictions = model.predict(
    X_sample_scaled
)

probabilities = model.predict_proba(
    X_sample_scaled
)[:, 1]


# =========================================================
# DISPLAY RESULTS
# =========================================================

print("\n" + "=" * 60)
print("REAL ORDER PREDICTION RESULTS")
print("=" * 60)

for i in range(
    len(predictions)
):

    actual = int(
        y_sample.iloc[i]
    )

    predicted = int(
        predictions[i]
    )

    probability = (
        probabilities[i]
    )

    actual_status = (
        "LATE"
        if actual == 1
        else "ON-TIME"
    )

    predicted_status = (
        "LATE"
        if predicted == 1
        else "ON-TIME"
    )

    result = (
        "CORRECT"
        if actual == predicted
        else "WRONG"
    )

    print("\n" + "-" * 60)

    print(
        f"Order {i + 1}"
    )

    print(
        f"Actual     : "
        f"{actual_status}"
    )

    print(
        f"Predicted  : "
        f"{predicted_status}"
    )

    print(
        f"Probability: "
        f"{probability * 100:.2f}%"
    )

    print(
        f"Result     : "
        f"{result}"
    )


# =========================================================
# SAMPLE TEST ACCURACY
# =========================================================

sample_accuracy = (
    (predictions == y_sample.values)
    .mean()
)


print("\n" + "=" * 60)
print("SAMPLE TEST SUMMARY")
print("=" * 60)

print(
    f"\nSamples Tested : "
    f"{sample_size}"
)

print(
    f"Correct        : "
    f"{(predictions == y_sample.values).sum()}"
)

print(
    f"Incorrect      : "
    f"{(predictions != y_sample.values).sum()}"
)

print(
    f"Sample Accuracy: "
    f"{sample_accuracy * 100:.2f}%"
)

print("\n" + "=" * 60)
print("REAL DATASET TEST COMPLETED")
print("=" * 60)
