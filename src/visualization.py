import os

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix


def generate_visualizations(
    model,
    X_test,
    y_test,
    model_name="Best Model"
):

    print("=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)

    # =========================================================
    # OUTPUT DIRECTORY
    # =========================================================

    output_dir = os.path.join(
        "outputs",
        "visualizations"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    # =========================================================
    # PREDICTIONS
    # =========================================================

    predictions = model.predict(X_test)

    # =========================================================
    # 1. CONFUSION MATRIX
    # =========================================================

    cm = confusion_matrix(
        y_test,
        predictions
    )

    plt.figure(
        figsize=(7, 5)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "On Time",
            "Late"
        ],
        yticklabels=[
            "On Time",
            "Late"
        ]
    )

    plt.title(
        f"Confusion Matrix - {model_name}"
    )

    plt.xlabel(
        "Predicted Class"
    )

    plt.ylabel(
        "Actual Class"
    )

    plt.tight_layout()

    confusion_path = os.path.join(
        output_dir,
        "confusion_matrix.png"
    )

    plt.savefig(
        confusion_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # 2. ACTUAL VS PREDICTED
    # =========================================================

    actual_counts = [
        (y_test == 0).sum(),
        (y_test == 1).sum()
    ]

    predicted_counts = [
        (predictions == 0).sum(),
        (predictions == 1).sum()
    ]

    labels = [
        "On Time",
        "Late"
    ]

    x = range(len(labels))

    width = 0.35

    plt.figure(
        figsize=(8, 5)
    )

    plt.bar(
        [i - width / 2 for i in x],
        actual_counts,
        width=width,
        label="Actual"
    )

    plt.bar(
        [i + width / 2 for i in x],
        predicted_counts,
        width=width,
        label="Predicted"
    )

    plt.xticks(
        list(x),
        labels
    )

    plt.title(
        f"Actual vs Predicted Delivery Risk - {model_name}"
    )

    plt.xlabel(
        "Delivery Status"
    )

    plt.ylabel(
        "Number of Orders"
    )

    plt.legend()

    plt.tight_layout()

    comparison_path = os.path.join(
        output_dir,
        "actual_vs_predicted.png"
    )

    plt.savefig(
        comparison_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # COMPLETION
    # =========================================================

    print(
        "\nVisualizations generated successfully!"
    )

    print("\nSaved files:")

    print(
        f"- {confusion_path}"
    )

    print(
        f"- {comparison_path}"
    )

    return {
        "confusion_matrix": confusion_path,
        "actual_vs_predicted": comparison_path
    }