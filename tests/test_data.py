
from src.data import read_orders, read_tickets, audit_orders, clean_orders

# Read raw datasets
orders = read_orders("data/raw/orders.csv")
tickets = read_tickets("data/raw/tickets.csv")

# Audit raw orders
audit = audit_orders(orders)

print("Raw orders shape:", audit["shape"])
print("Duplicate rows:", audit["duplicate_rows"])
print("\nMissing values:")
print(audit["missing_values"])

# Clean orders
cleaned_orders = clean_orders(orders)

print("\nCleaned orders shape:", cleaned_orders.shape)
print("Missing values after cleaning:", cleaned_orders.isnull().sum().sum())
print("Duplicate order IDs:", cleaned_orders["order_id"].duplicated().sum())
print("High-value orders flagged:", cleaned_orders["is_high_value_order"].sum())

# Save cleaned dataset
cleaned_orders.to_csv(
    "data/processed/orders_clean.csv",
    index=False
)

print("\nCleaned dataset saved successfully.")
