import os
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate


def validate_models(models, X_train, y_train):

    print("\n" + "=" * 60)
    print("CROSS-VALIDATION MODEL VALIDATION")
    print("=" * 60)

    # =========================================================
    # CROSS-VALIDATION CONFIGURATION
    # =========================================================

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    validation_results = {}

    # =========================================================
    # VALIDATE EACH MODEL
    # =========================================================

    for name, model in models.items():

        print("\n" + "-" * 60)
        print(f"Validating: {name}")
        print("-" * 60)

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        validation_results[name] = {
            "Accuracy Mean": scores["test_accuracy"].mean(),
            "Accuracy Std": scores["test_accuracy"].std(),

            "Precision Mean": scores["test_precision"].mean(),
            "Precision Std": scores["test_precision"].std(),

            "Recall Mean": scores["test_recall"].mean(),
            "Recall Std": scores["test_recall"].std(),

            "F1 Mean": scores["test_f1"].mean(),
            "F1 Std": scores["test_f1"].std(),

            "ROC AUC Mean": scores["test_roc_auc"].mean(),
            "ROC AUC Std": scores["test_roc_auc"].std()
        }

        print(
            f"Accuracy : "
            f"{validation_results[name]['Accuracy Mean']:.4f} "
            f"+/- {validation_results[name]['Accuracy Std']:.4f}"
        )

        print(
            f"Precision: "
            f"{validation_results[name]['Precision Mean']:.4f} "
            f"+/- {validation_results[name]['Precision Std']:.4f}"
        )

        print(
            f"Recall   : "
            f"{validation_results[name]['Recall Mean']:.4f} "
            f"+/- {validation_results[name]['Recall Std']:.4f}"
        )

        print(
            f"F1 Score : "
            f"{validation_results[name]['F1 Mean']:.4f} "
            f"+/- {validation_results[name]['F1 Std']:.4f}"
        )

        print(
            f"ROC AUC  : "
            f"{validation_results[name]['ROC AUC Mean']:.4f} "
            f"+/- {validation_results[name]['ROC AUC Std']:.4f}"
        )

    # =========================================================
    # CREATE VALIDATION DATAFRAME
    # =========================================================

    validation_df = pd.DataFrame(
        validation_results
    ).T

    validation_df = validation_df.sort_values(
        by="F1 Mean",
        ascending=False
    )

    print("\n" + "=" * 60)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 60)

    print(
        validation_df.round(4)
    )

    # =========================================================
    # SAVE VALIDATION REPORT
    # =========================================================

    output_dir = os.path.join(
        "outputs",
        "reports"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    output_path = os.path.join(
        output_dir,
        "cross_validation_results.csv"
    )

    validation_df.to_csv(
        output_path
    )

    print(
        f"\nValidation report saved: {output_path}"
    )

    return validation_df