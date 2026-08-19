import os
import joblib
import pandas as pd


# =========================================================
# FILE PATHS
# =========================================================

MODEL_PATH = os.path.join(
    "models",
    "best_model.pkl"
)

SCALER_PATH = os.path.join(
    "models",
    "scaler.pkl"
)


# =========================================================
# LOAD MODEL AND SCALER
# =========================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(
        f"Scaler not found: {SCALER_PATH}"
    )


model = joblib.load(
    MODEL_PATH
)

scaler = joblib.load(
    SCALER_PATH
)


# =========================================================
# GET EXACT TRAINING FEATURES
# =========================================================

FEATURE_NAMES = list(
    scaler.feature_names_in_
)


# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_delivery_risk(input_data):
    """
    Predict late delivery risk for a new order.

    Parameters
    ----------
    input_data : dict
        Dictionary containing all required model features.

    Returns
    -------
    dict
        Prediction class, delivery status,
        late probability and risk level.
    """

    # =====================================================
    # 1. CREATE DATAFRAME
    # =====================================================

    input_df = pd.DataFrame(
        [input_data]
    )

    # =====================================================
    # 2. CHECK REQUIRED FEATURES
    # =====================================================

    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if feature not in input_df.columns
    ]

    if missing_features:

        raise ValueError(
            "\nMissing input features:\n"
            + "\n".join(
                f"- {feature}"
                for feature in missing_features
            )
        )

    # =====================================================
    # 3. CHECK FOR EXTRA FEATURES
    # =====================================================

    extra_features = [
        feature
        for feature in input_df.columns
        if feature not in FEATURE_NAMES
    ]

    if extra_features:

        print(
            "\nWarning: Extra features ignored:"
        )

        for feature in extra_features:
            print(f"- {feature}")

    # =====================================================
    # 4. KEEP EXACT TRAINING FEATURE ORDER
    # =====================================================

    input_df = input_df[
        FEATURE_NAMES
    ]

    # =====================================================
    # 5. CHECK MISSING VALUES
    # =====================================================

    if input_df.isnull().any().any():

        missing_values = (
            input_df.columns[
                input_df.isnull().any()
            ].tolist()
        )

        raise ValueError(
            "\nInput contains missing values:\n"
            + "\n".join(
                f"- {feature}"
                for feature in missing_values
            )
        )

    # =====================================================
    # 6. ENSURE NUMERIC INPUT
    # =====================================================

    try:

        input_df = input_df.apply(
            pd.to_numeric
        )

    except Exception as error:

        raise ValueError(
            "\nAll prediction inputs must be "
            "numeric encoded values.\n"
            f"Details: {error}"
        )

    # =====================================================
    # 7. APPLY SAVED SCALER
    # =====================================================

    scaled_data = scaler.transform(
        input_df
    )

    # =====================================================
    # 8. MODEL PREDICTION
    # =====================================================

    prediction = model.predict(
        scaled_data
    )[0]

    # =====================================================
    # 9. PREDICTION PROBABILITY
    # =====================================================

    if hasattr(
        model,
        "predict_proba"
    ):

        probability = model.predict_proba(
            scaled_data
        )[0][1]

    else:

        probability = None

    # =====================================================
    # 10. RISK LEVEL
    # =====================================================

    if probability is None:

        risk_level = "UNKNOWN"

    elif probability >= 0.70:

        risk_level = "HIGH"

    elif probability >= 0.40:

        risk_level = "MEDIUM"

    else:

        risk_level = "LOW"

    # =====================================================
    # 11. DELIVERY STATUS
    # =====================================================

    if prediction == 1:

        delivery_status = "LATE DELIVERY"

    else:

        delivery_status = "ON-TIME DELIVERY"

    # =====================================================
    # 12. RETURN RESULT
    # =====================================================

    return {

        "prediction": int(
            prediction
        ),

        "delivery_status": (
            delivery_status
        ),

        "probability": (
            round(
                float(probability),
                4
            )
            if probability is not None
            else None
        ),

        "risk_level": risk_level
    }


# =========================================================
# DISPLAY MODEL INFORMATION
# =========================================================

def display_model_information():

    print("=" * 60)
    print(
        "LATE DELIVERY RISK PREDICTION MODULE"
    )
    print("=" * 60)

    print(
        "\nModel loaded successfully."
    )

    print(
        "Scaler loaded successfully."
    )

    print("\n" + "=" * 60)
    print(
        "MODEL FEATURE INFORMATION"
    )
    print("=" * 60)

    print(
        f"\nNumber of features: "
        f"{len(FEATURE_NAMES)}"
    )

    print(
        "\nFeatures expected by the model:"
    )

    for number, feature in enumerate(
        FEATURE_NAMES,
        start=1
    ):

        print(
            f"{number}. {feature}"
        )


# =========================================================
# SAMPLE PREDICTION
# =========================================================

if __name__ == "__main__":

    display_model_information()

    # =====================================================
    # SAMPLE ORDER
    # =====================================================

    sample_order = {

        "Type": 0,

        "Days for shipment (scheduled)": 4,

        "Benefit per order": 50.0,

        "Sales per customer": 200.0,

        "Category Id": 1,

        "Category Name": 1,

        "Customer City": 1,

        "Customer Country": 0,

        "Customer Segment": 1,

        "Customer State": 1,

        "Department Id": 1,

        "Department Name": 1,

        "Latitude": 10.0,

        "Longitude": 78.0,

        "Market": 1,

        "Order City": 1,

        "Order Country": 0,

        "Order Item Discount": 10.0,

        "Order Item Discount Rate": 0.10,

        "Order Item Product Price": 100.0,

        "Order Item Profit Ratio": 0.20,

        "Order Item Quantity": 1,

        "Sales": 100.0,

        "Order Item Total": 90.0,

        "Order Profit Per Order": 20.0,

        "Order Region": 1,

        "Order State": 1,

        "Product Name": 1,

        "Product Price": 100.0,

        "Shipping Mode": 1
    }

    # =====================================================
    # RUN SAMPLE PREDICTION
    # =====================================================

    print("\n" + "=" * 60)
    print(
        "RUNNING SAMPLE PREDICTION"
    )
    print("=" * 60)

    try:

        result = predict_delivery_risk(
            sample_order
        )

        print(
            "\nPrediction Successful!"
        )

        print(
            f"\nDelivery Status : "
            f"{result['delivery_status']}"
        )

        if result["probability"] is not None:

            print(
                f"Late Probability : "
                f"{result['probability'] * 100:.2f}%"
            )

        print(
            f"Risk Level       : "
            f"{result['risk_level']}"
        )

        print(
            f"Prediction Class : "
            f"{result['prediction']}"
        )

    except Exception as error:

        print(
            "\nPrediction failed."
        )

        print(
            f"Error: {error}"
        )

    print("\n" + "=" * 60)
    print(
        "PREDICTION MODULE READY"
    )
    print("=" * 60)
