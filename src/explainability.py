import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# FEATURE IMPORTANCE ANALYSIS
# =========================================================

def generate_feature_importance(
    model_path="models/best_model.pkl",
    scaler_path="models/scaler.pkl"
):

    print("=" * 60)
    print("MODEL EXPLAINABILITY")
    print("=" * 60)

    # =====================================================
    # 1. LOAD MODEL
    # =====================================================

    model = joblib.load(
        model_path
    )

    scaler = joblib.load(
        scaler_path
    )

    # =====================================================
    # 2. GET FEATURE NAMES
    # =====================================================

    feature_names = list(
        scaler.feature_names_in_
    )

    # =====================================================
    # 3. CHECK FEATURE IMPORTANCE
    # =====================================================

    if not hasattr(
        model,
        "feature_importances_"
    ):

        raise ValueError(
            "This model does not support "
            "feature_importances_."
        )

    importance = model.feature_importances_

    # =====================================================
    # 4. CREATE DATAFRAME
    # =====================================================

    importance_df = pd.DataFrame({

        "Feature": feature_names,

        "Importance": importance

    })

    # =====================================================
    # 5. SORT FEATURES
    # =====================================================

    importance_df = (
        importance_df
        .sort_values(
            by="Importance",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    # =====================================================
    # 6. DISPLAY TOP FEATURES
    # =====================================================

    print("\nTop 10 Important Features:\n")

    print(
        importance_df
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    # =====================================================
    # 7. CREATE OUTPUT DIRECTORIES
    # =====================================================

    report_dir = os.path.join(
        "outputs",
        "reports"
    )

    visualization_dir = os.path.join(
        "outputs",
        "visualizations"
    )

    os.makedirs(
        report_dir,
        exist_ok=True
    )

    os.makedirs(
        visualization_dir,
        exist_ok=True
    )

    # =====================================================
    # 8. SAVE CSV
    # =====================================================

    report_path = os.path.join(
        report_dir,
        "feature_importance.csv"
    )

    importance_df.to_csv(
        report_path,
        index=False
    )

    # =====================================================
    # 9. TOP 10 VISUALIZATION
    # =====================================================

    top_features = (
        importance_df
        .head(10)
        .sort_values(
            by="Importance"
        )
    )

    plt.figure(
        figsize=(10, 6)
    )

    plt.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    plt.title(
        "Top 10 Features Influencing Late Delivery Prediction"
    )

    plt.xlabel(
        "Feature Importance"
    )

    plt.ylabel(
        "Feature"
    )

    plt.tight_layout()

    chart_path = os.path.join(
        visualization_dir,
        "feature_importance.png"
    )

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =====================================================
    # 10. COMPLETION
    # =====================================================

    print(
        f"\nFeature importance report saved:"
        f"\n{report_path}"
    )

    print(
        f"\nFeature importance chart saved:"
        f"\n{chart_path}"
    )

    print(
        "\nExplainability analysis completed!"
    )

    return importance_df


# =========================================================
# RUN MODULE
# =========================================================

if __name__ == "__main__":

    generate_feature_importance()