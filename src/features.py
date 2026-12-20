
"""Feature engineering functions for Swiggy care orders."""

import pandas as pd


def build_features(df):
    """
    Generate date, delivery, order-value, distance-band,
    membership and one-hot encoded features.
    """
    features = df.copy()

    # Date-time features
    features["order_month"] = features["order_date"].dt.month
    features["order_dayofweek"] = features["order_date"].dt.dayofweek
    features["is_weekend"] = features["order_dayofweek"].isin([5, 6])

    # Delivery-related features
    features["delay_min"] = (
        features["actual_delivery_min"] - features["promised_eta_min"]
    )

    features["delay_ratio"] = (
        features["delay_min"] / features["promised_eta_min"]
    )

    # Order value per item
    features["value_per_item"] = (
        features["order_value_inr"] / features["items_count"]
    )

    # Distance bands: manually selected bins covering the full range
    distance_bins = [0, 3, 6, 10, float("inf")]
    distance_labels = [
        "Short",
        "Medium",
        "Long",
        "Very Long"
    ]

    features["distance_band"] = pd.cut(
        features["delivery_distance_km"],
        bins=distance_bins,
        labels=distance_labels,
        include_lowest=True
    )

    # Ordinal membership encoding
    membership_mapping = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    }

    features["membership_level_code"] = (
        features["membership_level"].map(membership_mapping)
    )

    # One-hot encoding of nominal categorical columns
    nominal_columns = [
        "city_tier",
        "cuisine_category",
        "payment_mode",
        "weather"
    ]

    features = pd.get_dummies(
        features,
        columns=nominal_columns,
        dtype=int
    )

    # Retain identifiers and target for later joins and modelling
    return features
