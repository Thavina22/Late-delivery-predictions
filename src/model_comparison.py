import os
import pandas as pd
import matplotlib.pyplot as plt


def generate_model_comparison(results):

    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    # Convert results dictionary to DataFrame
    comparison_df = pd.DataFrame(results).T

    # Keep only important evaluation metrics
    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC"
    ]

    comparison_df = comparison_df[metrics]

    # Sort models by F1 Score
    comparison_df = comparison_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    print("\nModel Performance Comparison:")
    print(comparison_df.round(4))

    # ---------------------------------------------------------
    # Save CSV report
    # ---------------------------------------------------------

    output_dir = os.path.join(
        "outputs",
        "reports"
    )

    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(
        output_dir,
        "model_comparison.csv"
    )

    comparison_df.to_csv(csv_path)

    # ---------------------------------------------------------
    # Generate comparison chart
    # ---------------------------------------------------------

    plot_dir = os.path.join(
        "outputs",
        "visualizations"
    )

    os.makedirs(plot_dir, exist_ok=True)

    plt.figure(figsize=(10, 6))

    comparison_df["F1 Score"].plot(
        kind="bar"
    )

    plt.title("Model Comparison - F1 Score")
    plt.xlabel("Model")
    plt.ylabel("F1 Score")
    plt.xticks(rotation=20)
    plt.ylim(0, 1)
    plt.tight_layout()

    chart_path = os.path.join(
        plot_dir,
        "model_comparison_f1.png"
    )

    plt.savefig(chart_path, dpi=300)
    plt.close()

    print("\nModel comparison report saved:")
    print(csv_path)

    print("\nModel comparison chart saved:")
    print(chart_path)

    print("\nBest Model based on F1 Score:")
    print(comparison_df.index[0])

    print(
        f"Best F1 Score: "
        f"{comparison_df.iloc[0]['F1 Score']:.4f}"
    )

    return comparison_df