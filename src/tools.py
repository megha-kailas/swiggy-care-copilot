"""Tools used by the Swiggy Care Copilot agent."""

import re
from pathlib import Path

import pandas as pd

from src.predict import predict_one, RISK_THRESHOLD
from src.rag import retrieve


ROOT = Path.cwd()
ORDERS_FILE = ROOT / "data" / "processed" / "orders_clean.csv"
POLICY_STORE = ROOT / "data" / "processed" / "section_chunk_store.jsonl"


def _validate_order_id(order_id):
    """Validate the required ORD followed by exactly six digits format."""
    return (
        isinstance(order_id, str)
        and re.fullmatch(r"ORD\d{6}", order_id) is not None
    )


def get_order_details(order_id):
    """
    Look up an order and return its customer-care details.

    Returns order ID, city, payment mode, promised and actual delivery
    minutes, delay, order value, and membership level.
    """
    if not _validate_order_id(order_id):
        return {"error": "Invalid order ID format. Expected ORD followed by six digits."}

    if not ORDERS_FILE.exists():
        return {"error": "Order data file is unavailable."}

    orders = pd.read_csv(ORDERS_FILE)
    match = orders.loc[orders["order_id"] == order_id]

    if match.empty:
        return {"error": f"Order {order_id} was not found."}

    row = match.iloc[0]
    delay = int(row["actual_delivery_min"] - row["promised_eta_min"])

    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_delivery_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": delay,
        "order_value_inr": float(row["order_value_inr"]),
        "membership_level": str(row["membership_level"])
    }


def check_delay_compensation(order_id):
    """
    Calculate late-delivery compensation according to policy P01.

    Delay of 60 minutes or more receives INR 100.
    Delay of 30 to 59 minutes receives INR 50.
    Delay below 30 minutes receives no compensation.
    """
    details = get_order_details(order_id)

    if "error" in details:
        return details

    delay = details["delay_min"]

    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0

    return {
        "order_id": order_id,
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01"
    }


def predict_refund_risk(order_id):
    """
    Predict refund-request probability for a known cleaned order.

    Uses the Part B champion model and its configured risk threshold.
    """
    details = get_order_details(order_id)

    if "error" in details:
        return details

    orders = pd.read_csv(ORDERS_FILE)
    row = orders.loc[orders["order_id"] == order_id]

    if row.empty:
        return {"error": f"Order {order_id} was not found."}

    order_dict = row.iloc[0].to_dict()
    order_dict.pop("refund_requested", None)

    try:
        probability = predict_one(order_dict, version="v2")
    except (ValueError, KeyError, FileNotFoundError) as exc:
        return {"error": f"Refund-risk prediction failed: {exc}"}

    return {
        "order_id": order_id,
        "refund_risk_probability": float(probability),
        "risk_threshold": float(RISK_THRESHOLD),
        "is_high_refund_risk": bool(probability >= RISK_THRESHOLD),
        "model_version": "v2"
    }


def search_policy(query):
    """
    Retrieve the three most relevant policy chunks for a customer query.

    Results include policy ID, text, chunk ID, and similarity score.
    """
    if not isinstance(query, str) or not query.strip():
        return {"error": "Policy search query cannot be empty."}

    results = retrieve(
        query=query,
        k=3,
        store=POLICY_STORE
    )

    return {
        "query": query,
        "results": results
    }
