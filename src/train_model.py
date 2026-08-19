import os
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


def train_models(X_train, X_test, y_train, y_test):
    trained_models = {}

    print("=" * 60)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 60)

    # =========================================================
    # MODEL DEFINITIONS
    # =========================================================

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
    }

    # =========================================================
    # STORAGE
    # =========================================================

    results = {}

    best_model = None
    best_model_name = None
    best_f1 = 0

    # =========================================================
    # TRAIN AND EVALUATE
    # =========================================================

    for name, model in models.items():

        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        # Train
        model.fit(X_train, y_train)
        trained_models[name] = model

        # Prediction
        predictions = model.predict(X_test)

        # Probability for ROC-AUC
        probabilities = model.predict_proba(X_test)[:, 1]

        # -----------------------------------------------------
        # Evaluation Metrics
        # -----------------------------------------------------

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

        # -----------------------------------------------------
        # Print Metrics
        # -----------------------------------------------------

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"ROC AUC  : {roc_auc:.4f}")

        # -----------------------------------------------------
        # Confusion Matrix
        # -----------------------------------------------------

        print("\nConfusion Matrix")
        print(
            confusion_matrix(
                y_test,
                predictions
            )
        )

        # -----------------------------------------------------
        # Classification Report
        # -----------------------------------------------------

        print("\nClassification Report")

        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        # =====================================================
        # STORE RESULTS
        # =====================================================

        results[name] = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": roc_auc
        }

        # =====================================================
        # BEST MODEL SELECTION
        # =====================================================

        if f1 > best_f1:

            best_f1 = f1
            best_model = model
            best_model_name = name

    # =========================================================
    # BEST MODEL
    # =========================================================

    print("\n" + "=" * 60)
    print("BEST MODEL")
    print("=" * 60)

    print(f"Model: {best_model_name}")
    print(f"Best F1 Score: {best_f1:.4f}")

    # =========================================================
    # SAVE BEST MODEL
    # =========================================================

    model_dir = "models"

    os.makedirs(
        model_dir,
        exist_ok=True
    )

    model_path = os.path.join(
        model_dir,
        "best_model.pkl"
    )

    joblib.dump(
        best_model,
        model_path
    )

    print(f"Model saved: {model_path}")

    # =========================================================
    # RETURN
    # =========================================================

    return best_model, results, trained_models