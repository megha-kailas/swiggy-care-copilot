"""Generate the Part A data audit report."""


from src.data import read_orders, audit_orders, clean_orders
from src.features import build_features


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]

    for row in rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")

    return "\n".join(lines)


orders = read_orders("data/raw/orders.csv")
audit = audit_orders(orders)

# Raw-data audit tables
dtype_rows = [
    (column, dtype)
    for column, dtype in audit["dtypes"].items()
]

missing_rows = [
    (column, count)
    for column, count in audit["missing_values"].items()
]

summary = audit["numeric_summary"]
summary_rows = [
    (stat, *[round(value, 2) for value in summary.loc[stat]])
    for stat in summary.index
]

numeric_headers = ["Statistic"] + list(summary.columns)

cleaned = clean_orders(orders)
features = build_features(cleaned)

report = f"""# Data Audit – Part A

## 1. Raw dataset overview

- Raw orders shape: {audit['shape']}
- Fully duplicated rows: {audit['duplicate_rows']}
- Cleaned orders shape: {cleaned.shape}
- Missing values after cleaning: {cleaned.isnull().sum().sum()}
- Duplicate order IDs after cleaning: {cleaned['order_id'].duplicated().sum()}
- High-value orders flagged: {int(cleaned['is_high_value_order'].sum())}

## 2. Column data types

{markdown_table(["Column", "Data type"], dtype_rows)}

## 3. Missing values in raw data

{markdown_table(["Column", "Missing count"], missing_rows)}

## 4. Numeric descriptive statistics

{markdown_table(numeric_headers, summary_rows)}

## 5. Cleaning decisions

- Exact duplicate rows were removed, keeping the first occurrence.
- `order_date` was parsed using the explicit format `%d-%m-%Y`.
- Missing `restaurant_rating` values were imputed using the median. The median is less affected by unusually high or low ratings than the mean.
- Missing `customer_age` values were imputed using the median because age is numeric and the median is robust to extreme values.
- `order_value_inr` outliers were flagged using the 1.5 × IQR rule and retained. Removing them could discard genuine high-value customer orders and distort business analysis.

## 6. Feature engineering decisions

- Distance bands use edges 0, 3, 6, 10 and infinity, with labels Short, Medium, Long and Very Long. These edges cover the full observed distance range.
- Membership levels use the explicit ordinal mapping Basic = 0, Silver = 1 and Gold = 2. Alphabetical encoding would not reliably preserve the business ranking of membership levels.
- Nominal columns were one-hot encoded because their categories do not have a natural order.
- Scaling was not performed during feature engineering. It will be fitted within the modelling workflow using training data only, preventing information from the test set from influencing scaling.
- Cleaning and customer segmentation statistics are computed on all rows by design. This is a known simplification of the assignment workflow.

## 7. Feature dataset validation

- Feature dataset shape: {features.shape}
- Missing values: {features.isnull().sum().sum()}
- Distance band counts:

{features['distance_band'].value_counts().to_string()}
"""

with open("docs/data_audit.md", "w", encoding="utf-8") as file:
    file.write(report)

print("Data audit report generated: docs/data_audit.md")