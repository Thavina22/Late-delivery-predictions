import os
import pandas as pd

from src.data_preprocessing import clean_data
from src.eda import perform_eda
from src.feature_engineering import feature_engineering
from src.model_preprocessing import preprocess_data
from src.feature_analysis import feature_analysis

from src.train_model import train_models
from src.hyperparameter_tuning import tune_decision_tree
from src.xgboost_model import train_xgboost

from src.model_comparison import generate_model_comparison
from src.visualization import generate_visualizations
from src.roc_curve import generate_roc_curve
from src.validation import validate_model


def main():

    # =========================================================
    # PROJECT HEADER
    # =========================================================

    print("=" * 60)
    print("APL LOGISTICS - LATE DELIVERY RISK PREDICTION")
    print("=" * 60)

    # =========================================================
    # 1. LOAD DATA
    # =========================================================

    data_path = os.path.join(
        "data",
        "raw",
        "APL_Logistics.csv"
    )

    df = pd.read_csv(
        data_path,
        encoding="latin1"
    )

    print("\n" + "=" * 60)
    print("DATA LOADED SUCCESSFULLY")
    print("=" * 60)

    print(
        "Dataset Shape:",
        df.shape
    )

    # =========================================================
    # 2. DATA CLEANING
    # =========================================================

    df = clean_data(df)

    # =========================================================
    # 3. EDA
    # =========================================================

    perform_eda(df)

    # =========================================================
    # 4. FEATURE ENGINEERING
    # =========================================================

    df = feature_engineering(df)

    # =========================================================
    # 5. FEATURE ANALYSIS
    # =========================================================

    feature_analysis(df)

    # =========================================================
    # 6. PREPROCESSING
    # =========================================================

    X_train, X_test, y_train, y_test = preprocess_data(
        df
    )

    # =========================================================
    # 7. BASE MODELS
    # =========================================================

    best_model, results, trained_models = train_models(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # =========================================================
    # 8. TUNED DECISION TREE
    # =========================================================

    tuned_model = tune_decision_tree(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Add tuned model
    trained_models[
        "Tuned Decision Tree"
    ] = tuned_model

    # =========================================================
    # 9. XGBOOST
    # =========================================================

    xgb_model, xgb_metrics = train_xgboost(
        X_train,
        X_test,
        y_train,
        y_test
    )

    trained_models[
        "XGBoost"
    ] = xgb_model

    results[
        "XGBoost"
    ] = xgb_metrics

    # =========================================================
    # 10. MODEL COMPARISON
    # =========================================================

    comparison_df = generate_model_comparison(
        results
    )

    # =========================================================
    # 11. ROC CURVE
    # =========================================================

    generate_roc_curve(
        trained_models,
        X_test,
        y_test
    )

    # =========================================================
    # 12. SELECT FINAL MODEL
    # =========================================================

    best_model_name = comparison_df.index[0]

    print("\n" + "=" * 60)
    print("FINAL MODEL SELECTION")
    print("=" * 60)

    print(
        "Selected Model:",
        best_model_name
    )

    # ---------------------------------------------------------
    # Get model from trained_models
    # ---------------------------------------------------------

    if best_model_name in trained_models:

        final_model = trained_models[
            best_model_name
        ]

    else:

        final_model = best_model

    # =========================================================
    # 13. FINAL VALIDATION
    # =========================================================

    validation_results = validate_model(
        final_model,
        X_test,
        y_test,
        model_name=best_model_name
    )

    # =========================================================
    # 14. VISUALIZATIONS
    # =========================================================

    generate_visualizations(
        final_model,
        X_test,
        y_test,
        model_name=best_model_name
    )

    # =========================================================
    # 15. PROJECT SUMMARY
    # =========================================================

    print("\n" + "=" * 60)
    print("PROJECT PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nFINAL MODEL")
    print("-" * 60)

    print(
        f"Model     : {best_model_name}"
    )

    print(
        f"Accuracy  : "
        f"{validation_results['Accuracy']:.4f}"
    )

    print(
        f"Precision : "
        f"{validation_results['Precision']:.4f}"
    )

    print(
        f"Recall    : "
        f"{validation_results['Recall']:.4f}"
    )

    print(
        f"F1 Score  : "
        f"{validation_results['F1 Score']:.4f}"
    )

    print(
        f"ROC AUC   : "
        f"{validation_results['ROC AUC']:.4f}"
    )

    print("\nGenerated Outputs:")
    print("- EDA plots")
    print("- Correlation heatmap")
    print("- Feature correlation report")
    print("- Feature correlation chart")
    print("- Model comparison CSV")
    print("- Model comparison F1 chart")
    print("- ROC curve comparison")
    print("- Confusion matrix")
    print("- Actual vs predicted visualization")
    print("- Scaler")
    print("- Saved machine learning models")

    print("\n" + "=" * 60)
    print("ALL PROCESSING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()