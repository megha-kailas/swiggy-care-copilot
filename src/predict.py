"""Part B and F: Single-order and batch refund-risk prediction."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path.cwd()

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

RISK_THRESHOLD = 0.20

MODEL_FILES = {
    "v1": MODEL_DIR / "model_v1.pkl",
    "v2": MODEL_DIR / "model_v2.pkl",
}

SEGMENT_FILE = DATA_DIR / "customer_segments.csv"
TRAINING_FILE = DATA_DIR / "orders_model.csv"


def load_model(version="v2"):
    """Load either the baseline model v1 or champion model v2."""

    if version not in MODEL_FILES:
        raise ValueError("version must be either 'v1' or 'v2'")

    model_path = MODEL_FILES[version]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


def _prepare_order(order_dict):
    """Build model features for one cleaned order."""

    order = pd.DataFrame([order_dict])

    if "refund_requested" in order.columns:
        order = order.drop(columns=["refund_requested"])

    required = [
        "customer_id",
        "order_date",
        "order_hour",
        "city",
        "city_tier",
        "cuisine_category",
        "membership_level",
        "payment_mode",
        "weather",
        "items_count",
        "order_value_inr",
        "delivery_distance_km",
        "promised_eta_min",
        "actual_delivery_min",
        "restaurant_rating",
        "customer_age",
        "customer_tenure_days",
        "orders_last_90d",
        "avg_order_value_inr",
    ]

    missing = [col for col in required if col not in order.columns]

    if missing:
        raise ValueError(
            f"Missing required order columns: {missing}"
        )

    if order["customer_id"].isna().any():
        raise ValueError("customer_id cannot be empty")

    # Support either DD-MM-YYYY or ISO date strings.
    order["order_date"] = pd.to_datetime(
        order["order_date"],
        errors="coerce",
        dayfirst=False,
    )

    if order["order_date"].isna().any():
        raise ValueError("Invalid order_date")

    # Build features using the Part A function.
    from src.features import build_features

    features = build_features(order)

    # Look up the segment for this customer.
    segments = pd.read_csv(SEGMENT_FILE)

    customer_id = order.iloc[0]["customer_id"]

    matching_segment = segments.loc[
        segments["customer_id"] == customer_id,
        "segment",
    ]

    if matching_segment.empty:
        raise ValueError(
            f"No existing customer segment found for {customer_id}. "
            "This prediction function requires a known customer."
        )

    features["segment"] = int(matching_segment.iloc[0])

    # The model was trained on these exact columns.
    model_columns = [
        col for col in pd.read_csv(TRAINING_FILE, nrows=0).columns
        if col not in [
            "order_id",
            "customer_id",
            "order_date",
            "city",
            "membership_level",
            "refund_requested",
        ]
    ]

    features = features.reindex(
        columns=model_columns,
        fill_value=0,
    )

    return features


def predict_one(order_dict, version="v2"):
    """
    Return refund risk probability for one cleaned order.

    Parameters
    ----------
    order_dict : dict
        Cleaned order fields, excluding refund_requested.
    version : str
        'v1' or 'v2'.

    Returns
    -------
    float
        Probability of refund_requested = 1.
    """

    model = load_model(version)

    features = _prepare_order(order_dict)

    probability = model.predict_proba(features)[0, 1]

    return float(probability)


def predict_batch(input_csv, output_csv, version="v2"):
    """
    Predict refund risk for every order in an input CSV.

    Returns a DataFrame containing the probabilities and flags.
    Also writes those results to output_csv.
    """

    input_path = Path(input_csv)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    orders = pd.read_csv(input_path)

    if orders.empty:
        raise ValueError("Input CSV contains no orders")

    if "refund_requested" in orders.columns:
        orders = orders.drop(columns=["refund_requested"])

    model = load_model(version)

    from src.features import build_features

    orders["order_date"] = pd.to_datetime(
        orders["order_date"],
        errors="coerce",
        dayfirst=False,
    )

    if orders["order_date"].isna().any():
        raise ValueError("Input contains invalid order_date values")

    features = build_features(orders)

    segments = pd.read_csv(SEGMENT_FILE)

    features = features.merge(
        segments[["customer_id", "segment"]],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    if features["segment"].isna().any():
        unknown = features.loc[
            features["segment"].isna(), "customer_id"
        ].unique().tolist()

        raise ValueError(
            f"Customers without a saved segment: {unknown[:10]}"
        )

    features["segment"] = features["segment"].astype(int)

    model_columns = [
        col for col in pd.read_csv(TRAINING_FILE, nrows=0).columns
        if col not in [
            "order_id",
            "customer_id",
            "order_date",
            "city",
            "membership_level",
            "refund_requested",
        ]
    ]

    features = features.reindex(
        columns=model_columns,
        fill_value=0,
    )

    probabilities = model.predict_proba(features)[:, 1]

    results = pd.DataFrame({
        "refund_risk_probability": probabilities,
        "predicted_risky": (
            probabilities >= RISK_THRESHOLD
        ).astype(int),
    })

    output = orders.copy().reset_index(drop=True)

    output["refund_risk_probability"] = (
        results["refund_risk_probability"]
    )

    output["predicted_risky"] = results["predicted_risky"]

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output.to_csv(output_path, index=False)

    return results


if __name__ == "__main__":

    print("Refund risk threshold:", RISK_THRESHOLD)

    model = load_model("v2")
    print("Champion model loaded:", type(model).__name__)

    print("Prediction module ready.")
