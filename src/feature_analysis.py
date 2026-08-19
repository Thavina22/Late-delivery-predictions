import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def feature_analysis(df):

    print("=" * 60)
    print("FEATURE ANALYSIS")
    print("=" * 60)

    # =========================================================
    # 1. SELECT NUMERICAL FEATURES
    # =========================================================

    numerical_df = df.select_dtypes(
        include=["int64", "float64"]
    )

    # =========================================================
    # 2. CORRELATION ANALYSIS
    # =========================================================

    correlation = numerical_df.corr()

    target_corr = (
        correlation["Late_delivery_risk"]
        .sort_values(
            ascending=False
        )
    )

    print(
        "\nCorrelation with Late Delivery Risk:\n"
    )

    print(
        target_corr
    )

    # =========================================================
    # 3. REMOVE TARGET FROM FEATURE LIST
    # =========================================================

    feature_corr = target_corr.drop(
        "Late_delivery_risk"
    )

    # =========================================================
    # 4. SAVE CORRELATION REPORT
    # =========================================================

    output_dir = os.path.join(
        "outputs",
        "reports"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    report_path = os.path.join(
        output_dir,
        "feature_correlation.csv"
    )

    feature_corr.to_csv(
        report_path,
        header=["Correlation"]
    )

    # =========================================================
    # 5. TOP FEATURES
    # =========================================================

    top_features = (
        feature_corr.abs()
        .sort_values(
            ascending=False
        )
        .head(10)
    )

    print(
        "\nTop 10 Features by Absolute Correlation:"
    )

    print(
        feature_corr.loc[
            top_features.index
        ]
    )

    # =========================================================
    # 6. FEATURE CORRELATION VISUALIZATION
    # =========================================================

    visualization_dir = os.path.join(
        "outputs",
        "visualizations"
    )

    os.makedirs(
        visualization_dir,
        exist_ok=True
    )

    plt.figure(
        figsize=(10, 6)
    )

    sns.barplot(
        x=top_features.values,
        y=top_features.index
    )

    plt.title(
        "Top Features Correlated with Late Delivery Risk"
    )

    plt.xlabel(
        "Correlation Coefficient"
    )

    plt.ylabel(
        "Feature"
    )

    plt.tight_layout()

    chart_path = os.path.join(
        visualization_dir,
        "feature_correlation.png"
    )

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # 7. COMPLETION
    # =========================================================

    print(
        "\nFeature analysis completed successfully!"
    )

    print(
        f"Correlation report saved: {report_path}"
    )

    print(
        f"Feature correlation chart saved: {chart_path}"
    )

    return target_corr