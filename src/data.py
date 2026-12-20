
"""Functions for reading, auditing and cleaning Swiggy care data."""

import pandas as pd


def read_orders(path):
    """Read the orders CSV and return a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read the tickets CSV and return a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """
    Audit the orders DataFrame.

    Returns dataset shape, column data types, missing-value counts,
    fully duplicated row count and numeric descriptive statistics.
    """
    audit = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing_values": df.isnull().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe()
    }

    return audit


def clean_orders(df):
    """
    Clean the orders DataFrame.

    - Remove exact duplicate rows, keeping the first occurrence.
    - Parse order_date using the explicit DD-MM-YYYY format.
    - Impute missing restaurant_rating and customer_age with medians.
    - Flag order_value_inr outliers using the IQR rule.
    - Retain outliers rather than deleting them.
    """
    cleaned = df.copy()

    # Remove exact duplicate rows
    cleaned = cleaned.drop_duplicates(keep="first").copy()

    # Convert date text into datetime
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"],
        format="%d-%m-%Y"
    )

    # Impute missing values using column medians
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(
        cleaned["restaurant_rating"].median()
    )

    cleaned["customer_age"] = cleaned["customer_age"].fillna(
        cleaned["customer_age"].median()
    )

    # Identify high-value outliers using the IQR rule
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_fence)
        | (cleaned["order_value_inr"] > upper_fence)
    )

    return cleaned
