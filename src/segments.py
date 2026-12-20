"""Part B: Customer segmentation using K-Means."""

from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# Project root: run this script from the repository root.
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from src.features import build_features


DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

SEGMENT_FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]

SEGMENT_NAMES = {
    0: "New / Low-Frequency Customers",
    1: "Loyal Frequent Customers",
    2: "Premium Customers",
}


def build_customer_table(orders):
    """Create one row per customer."""

    customer_table = (
        orders.groupby("customer_id")
        .agg(
            orders_last_90d=("orders_last_90d", "first"),
            avg_order_value_inr=("avg_order_value_inr", "first"),
            customer_tenure_days=("customer_tenure_days", "first"),
        )
        .reset_index()
    )

    return customer_table


def evaluate_kmeans(customer_table):
    """Evaluate K-Means for K=2 through K=6."""

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        customer_table[SEGMENT_FEATURES]
    )

    results = []

    for k in range(2, 7):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10,
        )

        labels = model.fit_predict(X_scaled)

        results.append({
            "K": k,
            "Inertia": round(model.inertia_, 3),
            "Silhouette Score": round(
                silhouette_score(X_scaled, labels), 4
            ),
        })

    return pd.DataFrame(results)


def fit_segments(orders):
    """Fit final K=3 model and assign segments to orders."""

    customer_table = build_customer_table(orders)

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        customer_table[SEGMENT_FEATURES]
    )

    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10,
    )

    customer_table["segment"] = model.fit_predict(X_scaled)

    # Required customer-to-segment mapping.
    customer_segments = customer_table[
        ["customer_id", "segment"]
    ].copy()

    # Join segment labels to every order.
    orders_model = orders.merge(
        customer_segments,
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    # Customer-level segment profiles.
    profiles = (
        customer_table.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            orders_last_90d=("orders_last_90d", "mean"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            customer_tenure_days=("customer_tenure_days", "mean"),
        )
        .reset_index()
    )

    # Order-level refund rate.
    refund_rates = (
        orders_model.groupby("segment")["refund_requested"]
        .mean()
        .reset_index(name="refund_rate")
    )

    profiles = profiles.merge(
        refund_rates,
        on="segment",
        how="left",
    )

    profiles["business_name"] = (
        profiles["segment"].map(SEGMENT_NAMES)
    )

    return (
        orders_model,
        customer_segments,
        profiles,
        scaler,
        model,
    )


def main():

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load Part A cleaned dataset.
    orders_clean = pd.read_csv(
        DATA_DIR / "orders_clean.csv"
    )

    # Convert saved date strings to datetime.
    orders_clean["order_date"] = pd.to_datetime(
        orders_clean["order_date"],
        errors="raise",
    )

    print("Cleaned orders:", orders_clean.shape)

    # Rebuild Part A features.
    orders_features = build_features(orders_clean)

    print("Feature table:", orders_features.shape)

    # Validate customer-level dataset.
    customer_table = build_customer_table(orders_features)

    print("Customer-level table:", customer_table.shape)

    assert customer_table["customer_id"].is_unique
    assert len(customer_table) == 1048

    # Evaluate K from 2 to 6.
    evaluation = evaluate_kmeans(customer_table)

    evaluation.to_csv(
        DATA_DIR / "kmeans_evaluation.csv",
        index=False,
    )

    print("\nK-Means evaluation:")
    print(evaluation.to_string(index=False))

    # Fit final K=3 model.
    (
        orders_model,
        customer_segments,
        profiles,
        scaler,
        model,
    ) = fit_segments(orders_features)

    # Validate output datasets.
    assert len(orders_model) == 4000
    assert len(customer_segments) == 1048
    assert orders_model["segment"].notna().all()
    assert customer_segments["customer_id"].is_unique

    # Save required datasets.
    orders_model.to_csv(
        DATA_DIR / "orders_model.csv",
        index=False,
    )

    customer_segments.to_csv(
        DATA_DIR / "customer_segments.csv",
        index=False,
    )

    profiles.to_csv(
        DATA_DIR / "segment_profiles.csv",
        index=False,
    )

    # Save fitted scaler and K-Means model together.
    joblib.dump(
        {
            "scaler": scaler,
            "model": model,
        },
        MODEL_DIR / "segmenter.pkl",
    )

    print("\nSegment profiles:")
    print(profiles.round(3).to_string(index=False))

    print("\nGenerated files:")
    print("data/processed/kmeans_evaluation.csv")
    print("data/processed/orders_model.csv")
    print("data/processed/customer_segments.csv")
    print("data/processed/segment_profiles.csv")
    print("models/segmenter.pkl")

    print("\nAll segmentation validations passed.")


if __name__ == "__main__":
    main()
