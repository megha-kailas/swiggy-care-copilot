
from src.data import read_orders, clean_orders
from src.features import build_features

orders = read_orders("data/raw/orders.csv")
cleaned = clean_orders(orders)

features = build_features(cleaned)

print("Feature dataset shape:", features.shape)
print("\nFirst five rows:")
print(features.head())

print("\nMissing values:", features.isnull().sum().sum())
print("Distance bands:")
print(features["distance_band"].value_counts())

features.to_csv(
    "data/processed/orders_features.csv",
    index=False
)

print("\nFeature dataset saved successfully.")
