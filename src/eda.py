import os

import matplotlib.pyplot as plt
import seaborn as sns


def perform_eda(df):

    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # =========================================================
    # OUTPUT DIRECTORIES
    # =========================================================

    output_dir = os.path.join(
        "outputs",
        "plots"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    # Consistent plotting style
    sns.set_theme(
        style="whitegrid"
    )

    # =========================================================
    # BASIC DATASET INFORMATION
    # =========================================================

    print("\nDataset Information")
    print("-" * 60)

    print(f"Number of Records : {df.shape[0]}")
    print(f"Number of Features: {df.shape[1]}")

    # =========================================================
    # 1. TARGET VARIABLE DISTRIBUTION
    # =========================================================

    plt.figure(figsize=(7, 5))

    sns.countplot(
        x="Late_delivery_risk",
        data=df
    )

    plt.title(
        "Late Delivery Risk Distribution",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Late Delivery Risk")
    plt.ylabel("Number of Orders")

    plt.xticks(
        [0, 1],
        ["On Time", "Late"]
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "late_delivery_distribution.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # 2. SHIPPING MODE DISTRIBUTION
    # =========================================================

    plt.figure(figsize=(8, 5))

    sns.countplot(
        x="Shipping Mode",
        data=df,
        order=df["Shipping Mode"].value_counts().index
    )

    plt.title(
        "Shipping Mode Distribution",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Shipping Mode")
    plt.ylabel("Number of Orders")

    plt.xticks(
        rotation=20
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "shipping_mode_distribution.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # 3. DELIVERY STATUS
    # =========================================================

    plt.figure(figsize=(9, 5))

    sns.countplot(
        y="Delivery Status",
        data=df,
        order=df["Delivery Status"].value_counts().index
    )

    plt.title(
        "Delivery Status Distribution",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Number of Orders")
    plt.ylabel("Delivery Status")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "delivery_status.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # 4. CUSTOMER SEGMENT
    # =========================================================

    plt.figure(figsize=(8, 5))

    sns.countplot(
        x="Customer Segment",
        data=df,
        order=df["Customer Segment"].value_counts().index
    )

    plt.title(
        "Customer Segment Distribution",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Customer Segment")
    plt.ylabel("Number of Orders")

    plt.xticks(
        rotation=15
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "customer_segment.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # 5. SALES DISTRIBUTION
    # =========================================================

    plt.figure(figsize=(8, 5))

    sns.histplot(
        df["Sales"],
        bins=40,
        kde=True
    )

    plt.title(
        "Sales Distribution",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Sales")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "sales_distribution.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # 6. PRODUCT PRICE DISTRIBUTION
    # =========================================================

    plt.figure(figsize=(8, 5))

    sns.histplot(
        df["Product Price"],
        bins=40,
        kde=True
    )

    plt.title(
        "Product Price Distribution",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Product Price")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "product_price_distribution.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # 7. ORDER PROFIT DISTRIBUTION
    # =========================================================

    plt.figure(figsize=(8, 5))

    sns.histplot(
        df["Order Profit Per Order"],
        bins=40,
        kde=True
    )

    plt.title(
        "Order Profit Distribution",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Order Profit")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "profit_distribution.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # 8. ACTUAL SHIPPING DAYS
    # =========================================================

    plt.figure(figsize=(8, 5))

    sns.countplot(
        x="Days for shipping (real)",
        data=df
    )

    plt.title(
        "Actual Shipping Days Distribution",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Actual Shipping Days")
    plt.ylabel("Number of Orders")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "shipping_days.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # 9. SHIPPING MODE VS LATE DELIVERY
    # =========================================================

    plt.figure(figsize=(9, 5))

    sns.countplot(
        x="Shipping Mode",
        hue="Late_delivery_risk",
        data=df
    )

    plt.title(
        "Shipping Mode vs Late Delivery Risk",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Shipping Mode")
    plt.ylabel("Number of Orders")

    plt.xticks(
        rotation=15
    )

    plt.legend(
        title="Late Delivery Risk",
        labels=["On Time", "Late"]
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "shipping_vs_late.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # 10. MARKET DISTRIBUTION
    # =========================================================

    plt.figure(figsize=(10, 6))

    sns.countplot(
        y="Market",
        data=df,
        order=df["Market"].value_counts().index
    )

    plt.title(
        "Orders by Market",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Number of Orders")
    plt.ylabel("Market")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "market_distribution.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # 11. CORRELATION HEATMAP
    # =========================================================

    numeric_df = df.select_dtypes(
        include=["int64", "float64"]
    )

    correlation = numeric_df.corr()

    plt.figure(
        figsize=(16, 10)
    )

    sns.heatmap(
        correlation,
        annot=False,
        cmap="coolwarm",
        linewidths=0.5
    )

    plt.title(
        "Feature Correlation Heatmap",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "correlation_heatmap.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # =========================================================
    # EDA SUMMARY
    # =========================================================

    print("\nEDA Visualizations Generated:")
    print("- Late delivery risk distribution")
    print("- Shipping mode distribution")
    print("- Delivery status distribution")
    print("- Customer segment distribution")
    print("- Sales distribution")
    print("- Product price distribution")
    print("- Order profit distribution")
    print("- Actual shipping days distribution")
    print("- Shipping mode vs late delivery")
    print("- Market distribution")
    print("- Correlation heatmap")

    print("\nEDA Completed Successfully!")

    print(
        f"\nPlots saved to: {output_dir}"
    )