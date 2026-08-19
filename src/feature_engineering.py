
import os

import joblib
import pandas as pd


def feature_engineering(df):

    print("=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)

    # =========================================================
    # 1. REMOVE IDENTIFICATION / PERSONAL INFORMATION
    # =========================================================

    personal_columns = [
        "Customer Fname",
        "Customer Lname",
        "Customer Street",
        "Customer Zipcode",
        "Customer Id",
        "Order Customer Id"
    ]

    # =========================================================
    # 2. REMOVE DATA LEAKAGE FEATURES
    # =========================================================

    leakage_columns = [
        "Days for shipping (real)",
        "Delivery Status",
        "Order Status"
    ]

    # =========================================================
    # 3. COMBINE COLUMNS
    # =========================================================

    drop_columns = (
        personal_columns
        + leakage_columns
    )

    # =========================================================
    # 4. REMOVE COLUMNS
    # =========================================================

    existing_columns = [
        column
        for column in drop_columns
        if column in df.columns
    ]

    df = df.drop(
        columns=existing_columns
    )

    # =========================================================
    # 5. ENCODE CATEGORICAL FEATURES
    # =========================================================

    categorical_columns = (
        df.select_dtypes(
            include=["object"]
        ).columns.tolist()
    )

    encoders = {}

    for column in categorical_columns:

        # Convert values to strings
        df[column] = (
            df[column]
            .fillna("Unknown")
            .astype(str)
        )

        # Create category mapping
        categories = sorted(
            df[column].unique()
        )

        encoder = {
            category: index
            for index, category
            in enumerate(categories)
        }

        encoders[column] = encoder

        # Apply encoding
        df[column] = df[column].map(
            encoder
        )

    # =========================================================
    # 6. ENSURE NUMERICAL DATA
    # =========================================================

    df = df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # =========================================================
    # 7. HANDLE MISSING VALUES
    # =========================================================

    if df.isnull().sum().sum() > 0:

        df = df.fillna(
            df.median(
                numeric_only=True
            )
        )

    # =========================================================
    # 8. SAVE CATEGORICAL ENCODERS
    # =========================================================

    model_dir = "models"

    os.makedirs(
        model_dir,
        exist_ok=True
    )

    encoder_path = os.path.join(
        model_dir,
        "categorical_encoders.pkl"
    )

    joblib.dump(
        encoders,
        encoder_path
    )

    # =========================================================
    # 9. DISPLAY RESULTS
    # =========================================================

    print("\nRemoved Columns:")

    for column in existing_columns:
        print(f"- {column}")

    print(
        "\nCategorical Features Encoded:",
        len(categorical_columns)
    )

    print("\nEncoded Columns:")

    for column in categorical_columns:
        print(f"- {column}")

    print(
        "\nCategorical encoders saved:",
        encoder_path
    )

    print(
        "\nFeature Engineering Completed!"
    )

    print(
        "\nDataset Shape:",
        df.shape
    )

    return df

