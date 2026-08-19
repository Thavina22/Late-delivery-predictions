import os
import joblib

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def train_xgboost(X_train, X_test, y_train, y_test):

    print("\n" + "=" * 60)
    print("XGBOOST")
    print("=" * 60)

    print("\nTraining XGBoost...")

    # =========================================================
    # MODEL
    # =========================================================

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )

    # =========================================================
    # TRAIN
    # =========================================================

    model.fit(
        X_train,
        y_train
    )

    # =========================================================
    # PREDICTIONS
    # =========================================================

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    # =========================================================
    # METRICS
    # =========================================================

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    # =========================================================
    # DISPLAY RESULTS
    # =========================================================

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC AUC  : {roc_auc:.4f}")

    print("\nConfusion Matrix")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    print("\nClassification Report")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # =========================================================
    # SAVE MODEL
    # =========================================================

    model_dir = "models"

    os.makedirs(
        model_dir,
        exist_ok=True
    )

    model_path = os.path.join(
        model_dir,
        "xgboost_model.pkl"
    )

    joblib.dump(
        model,
        model_path
    )

    print(
        f"\nXGBoost model saved: {model_path}"
    )

    # =========================================================
    # RETURN MODEL + METRICS
    # =========================================================

    metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    }

    return model, metrics