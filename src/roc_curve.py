import os

import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    auc
)


def generate_roc_curve(
    models,
    X_test,
    y_test
):

    print("=" * 60)
    print("ROC CURVE ANALYSIS")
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
    # CREATE ROC PLOT
    # =========================================================

    plt.figure(
        figsize=(10, 7)
    )

    # =========================================================
    # GENERATE ROC CURVE FOR EACH MODEL
    # =========================================================

    for name, model in models.items():

        # -----------------------------------------------------
        # Check probability support
        # -----------------------------------------------------

        if not hasattr(
            model,
            "predict_proba"
        ):
            print(
                f"Skipping {name}: "
                "predict_proba() not available."
            )
            continue

        # -----------------------------------------------------
        # Probability of Late Delivery
        # -----------------------------------------------------

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        # -----------------------------------------------------
        # ROC Curve
        # -----------------------------------------------------

        fpr, tpr, _ = roc_curve(
            y_test,
            probabilities
        )

        # -----------------------------------------------------
        # AUC
        # -----------------------------------------------------

        roc_auc = auc(
            fpr,
            tpr
        )

        # -----------------------------------------------------
        # Plot
        # -----------------------------------------------------

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{name} (AUC = {roc_auc:.4f})"
        )

    # =========================================================
    # RANDOM CLASSIFIER REFERENCE
    # =========================================================

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1,
        label="Random Classifier"
    )

    # =========================================================
    # PLOT FORMATTING
    # =========================================================

    plt.title(
        "ROC Curve Comparison - Late Delivery Risk Prediction"
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.legend(
        loc="lower right"
    )

    plt.grid(
        alpha=0.3
    )

    plt.xlim(
        0,
        1
    )

    plt.ylim(
        0,
        1.05
    )

    plt.tight_layout()

    # =========================================================
    # SAVE
    # =========================================================

    output_path = os.path.join(
        output_dir,
        "roc_curve_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"\nROC curve saved: {output_path}"
    )

    return output_path