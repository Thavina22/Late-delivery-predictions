import pandas as pd


def analyze_target_leakage(df):

    print("\n" + "=" * 60)
    print("TARGET LEAKAGE ANALYSIS")
    print("=" * 60)

    target = "Late_delivery_risk"

    suspicious_columns = [
        "Late_delivery_risk",
        "Delivery Status",
        "Days for shipping (real)",
        "Days for shipment (scheduled)",
        "Order Status",
        "Shipping Mode"
    ]

    existing_columns = [
        col for col in suspicious_columns
        if col in df.columns
    ]

    print("\nPotentially Important Features:\n")

    for col in existing_columns:

        print("-" * 60)
        print(f"Column: {col}")

        print(
            "Unique values:",
            df[col].nunique()
        )

        print(
            "Data type:",
            df[col].dtype
        )

        if df[col].dtype == "object":

            print(
                "Sample values:",
                df[col].unique()[:10]
            )

        else:

            print(
                "Min:",
                df[col].min()
            )

            print(
                "Max:",
                df[col].max()
            )

    # =========================================================
    # CHECK DELIVERY STATUS VS TARGET
    # =========================================================

    if "Delivery Status" in df.columns:

        print("\n" + "=" * 60)
        print("DELIVERY STATUS VS TARGET")
        print("=" * 60)

        print(
            pd.crosstab(
                df["Delivery Status"],
                df[target],
                normalize="index"
            )
        )

    # =========================================================
    # CHECK REAL SHIPPING DAYS VS TARGET
    # =========================================================

    if "Days for shipping (real)" in df.columns:

        print("\n" + "=" * 60)
        print("ACTUAL SHIPPING DAYS VS TARGET")
        print("=" * 60)

        print(
            df.groupby(target)[
                "Days for shipping (real)"
            ].mean()
        )

    # =========================================================
    # CHECK SCHEDULED SHIPPING DAYS VS TARGET
    # =========================================================

    if "Days for shipment (scheduled)" in df.columns:

        print("\n" + "=" * 60)
        print("SCHEDULED SHIPPING DAYS VS TARGET")
        print("=" * 60)

        print(
            df.groupby(target)[
                "Days for shipment (scheduled)"
            ].mean()
        )

    print("\n" + "=" * 60)
    print("LEAKAGE ANALYSIS COMPLETED")
    print("=" * 60)