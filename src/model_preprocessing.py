import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data(df):

    print("=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)

    # =========================================================
    # 1. SEPARATE FEATURES AND TARGET
    # =========================================================

    X = df.drop(
        "Late_delivery_risk",
        axis=1
    )

    y = df[
        "Late_delivery_risk"
    ]

    print(
        f"\nFeatures: {X.shape[1]}"
    )

    print(
        f"Target: Late_delivery_risk"
    )

    # =========================================================
    # 2. TRAIN / TEST SPLIT
    # =========================================================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # =========================================================
    # 3. FEATURE SCALING
    # =========================================================

    scaler = StandardScaler()

    # Fit ONLY on training data
    X_train = scaler.fit_transform(
        X_train
    )

    # Apply the already-fitted scaler
    X_test = scaler.transform(
        X_test
    )

    # =========================================================
    # 4. SAVE SCALER
    # =========================================================

    model_dir = "models"

    os.makedirs(
        model_dir,
        exist_ok=True
    )

    scaler_path = os.path.join(
        model_dir,
        "scaler.pkl"
    )

    joblib.dump(
        scaler,
        scaler_path
    )

    # =========================================================
    # 5. DISPLAY INFORMATION
    # =========================================================

    print("\n" + "=" * 60)
    print("DATA PREPROCESSING COMPLETED")
    print("=" * 60)

    print(
        "Training Samples :",
        X_train.shape
    )

    print(
        "Testing Samples  :",
        X_test.shape
    )

    print(
        "Scaler saved     :",
        scaler_path
    )

    # =========================================================
    # 6. RETURN
    # =========================================================

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )