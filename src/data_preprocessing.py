import pandas as pd


def clean_data(df):
    """
    Cleans the APL Logistics dataset.

    Operations:
    - Handles missing customer information
    - Handles missing zipcode values
    - Removes duplicate records
    - Reports data quality before and after cleaning
    """

    print("=" * 60)
    print("DATA CLEANING")
    print("=" * 60)

    # =========================================================
    # 1. CREATE COPY
    # =========================================================

    df = df.copy()

    # =========================================================
    # 2. DATA QUALITY BEFORE CLEANING
    # =========================================================

    missing_before = df.isnull().sum().sum()

    print(
        f"\nTotal Missing Values Before Cleaning: "
        f"{missing_before}"
    )

    duplicates_before = df.duplicated().sum()

    print(
        f"Duplicate Records Before Cleaning: "
        f"{duplicates_before}"
    )

    # =========================================================
    # 3. HANDLE MISSING LAST NAMES
    # =========================================================

    if "Customer Lname" in df.columns:

        df["Customer Lname"] = (
            df["Customer Lname"]
            .fillna("Unknown")
        )

    # =========================================================
    # 4. HANDLE MISSING ZIPCODES
    # =========================================================

    if "Customer Zipcode" in df.columns:

        median_zipcode = (
            df["Customer Zipcode"]
            .median()
        )

        df["Customer Zipcode"] = (
            df["Customer Zipcode"]
            .fillna(median_zipcode)
        )

    # =========================================================
    # 5. HANDLE REMAINING MISSING VALUES
    # =========================================================

    # Check whether any missing values remain
    remaining_missing = df.isnull().sum()

    remaining_missing = (
        remaining_missing[
            remaining_missing > 0
        ]
    )

    if not remaining_missing.empty:

        print(
            "\nRemaining Missing Values:"
        )

        print(
            remaining_missing
        )

    # =========================================================
    # 6. REMOVE DUPLICATES
    # =========================================================

    before_rows = len(df)

    df = df.drop_duplicates()

    after_rows = len(df)

    duplicates_removed = (
        before_rows - after_rows
    )

    # =========================================================
    # 7. DATA QUALITY AFTER CLEANING
    # =========================================================

    missing_after = (
        df.isnull()
        .sum()
        .sum()
    )

    print(
        "\nMissing Values After Cleaning:"
    )

    print(
        df.isnull().sum()
    )

    print(
        f"\nDuplicates Removed: "
        f"{duplicates_removed}"
    )

    print(
        f"Dataset Shape After Cleaning: "
        f"{df.shape}"
    )

    # =========================================================
    # 8. COMPLETION
    # =========================================================

    print(
        "\nData cleaning completed successfully!"
    )

    return df