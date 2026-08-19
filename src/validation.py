import os
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def validate_model(
    model,
    X_test,
    y_test,
    model_name="Final Model"
):

    print("=" * 60)
    print("FINAL MODEL VALIDATION")
    print("=" * 60)

    # =========================================================
    # 1. GENERATE PREDICTIONS
    # =========================================================

    predictions = model.predict(X_test)

    # Probability of Late Delivery
    probabilities = model.predict_proba(X_test)[:, 1]

    # =========================================================
    # 2. CALCULATE METRICS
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
    # 3. DISPLAY RESULTS
    # =========================================================

    print("\n" + "=" * 60)
    print(f"{model_name} - VALIDATION RESULTS")
    print("=" * 60)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC AUC  : {roc_auc:.4f}")

    # =========================================================
    # 4. CONFUSION MATRIX
    # =========================================================

    print("\nConfusion Matrix")

    cm = confusion_matrix(
        y_test,
        predictions
    )

    print(cm)

    # =========================================================
    # 5. CLASSIFICATION REPORT
    # =========================================================

    print("\nClassification Report")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "On Time",
                "Late"
            ],
            zero_division=0
        )
    )

    # =========================================================
    # 6. VALIDATION INTERPRETATION
    # =========================================================

    print("=" * 60)
    print("VALIDATION INTERPRETATION")
    print("=" * 60)

    print(
        f"\nThe model correctly classified "
        f"{accuracy * 100:.2f}% of test orders."
    )

    print(
        f"Among predicted late deliveries, "
        f"{precision * 100:.2f}% were actually late."
    )

    print(
        f"The model detected "
        f"{recall * 100:.2f}% of actual late deliveries."
    )

    print(
        f"Overall F1 Score: {f1:.4f}"
    )

    print(
        f"ROC-AUC Score: {roc_auc:.4f}"
    )

    # =========================================================
    # 7. RETURN VALIDATION RESULTS
    # =========================================================

    validation_results = {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc,
        "Confusion Matrix": cm
    }

    return validation_results