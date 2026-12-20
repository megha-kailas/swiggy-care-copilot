
"""Generate exploratory data analysis findings for Part A."""

from src.data import read_orders, clean_orders


def markdown_table(headers, rows):
    """Convert data into a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]

    for row in rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")

    return "\n".join(lines)


# Read and clean the raw orders
orders = read_orders("data/raw/orders.csv")
df = clean_orders(orders)

# Columns required for numerical EDA
numeric_columns = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating"
]

# Five-number summaries
five_number_rows = []

for column in numeric_columns:
    values = df[column]
    five_number_rows.append([
        column,
        round(values.min(), 2),
        round(values.quantile(0.25), 2),
        round(values.median(), 2),
        round(values.quantile(0.75), 2),
        round(values.max(), 2)
    ])

five_number_table = markdown_table(
    ["Column", "Min", "Q1", "Median", "Q3", "Max"],
    five_number_rows
)

# IQR outlier counts
outlier_rows = []

for column in numeric_columns:
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    count = (
        (df[column] < lower_fence) |
        (df[column] > upper_fence)
    ).sum()

    outlier_rows.append([column, int(count)])

outlier_table = markdown_table(
    ["Column", "IQR outlier count"],
    outlier_rows
)

# Skewness of numerical columns
skewness = df.select_dtypes(include="number").skew().sort_values(
    key=abs,
    ascending=False
)

skew_rows = [
    [column, round(value, 3)]
    for column, value in skewness.items()
]

skew_table = markdown_table(
    ["Column", "Skewness"],
    skew_rows
)

most_skewed = skewness.index[0]
most_skewed_value = skewness.iloc[0]

# Correlations with refund_requested
correlations = (
    df.select_dtypes(include="number")
    .corr()["refund_requested"]
    .drop("refund_requested")
)

correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
)

correlation_rows = [
    [column, round(value, 3)]
    for column, value in correlations.items()
]

correlation_table = markdown_table(
    ["Numerical feature", "Correlation with refund_requested"],
    correlation_rows
)

# Refund rate by categorical columns
def refund_rate_table(column):
    grouped = (
        df.groupby(column, observed=True)["refund_requested"]
        .agg(["mean", "count"])
        .reset_index()
    )

    rows = [
        [row[column], row["count"], f'{row["mean"] * 100:.2f}%']
        for _, row in grouped.iterrows()
    ]

    return markdown_table(
        [column, "Orders", "Refund rate"],
        rows
    )


city_refunds = refund_rate_table("city_tier")
payment_refunds = refund_rate_table("payment_mode")
weather_refunds = refund_rate_table("weather")

# Build the report
report = f"""# Exploratory Data Analysis – Part A

## 1. Five-number summaries

{five_number_table}

## 2. IQR outlier counts

Outliers are identified using the 1.5 × IQR rule.

{outlier_table}

## 3. Skewness analysis

{skew_table}

The most skewed numerical feature by absolute skewness is
`{most_skewed}` with a skewness value of {most_skewed_value:.3f}.

A strongly positive skew indicates a longer right tail, often caused
by a small number of unusually large observations. A negative skew
indicates a longer left tail. The distribution should be interpreted
alongside the five-number summary and outlier counts.

## 4. Correlation with refund_requested

Features are sorted by absolute correlation, from strongest to weakest.

{correlation_table}

Correlation indicates association, not causation.

## 5. Refund rate by city tier

{city_refunds}

## 6. Refund rate by payment mode

{payment_refunds}

## 7. Refund rate by weather

{weather_refunds}
"""

with open("docs/eda_findings.md", "w", encoding="utf-8") as file:
    file.write(report)

print("EDA report generated: docs/eda_findings.md")
print("Most skewed numerical feature:", most_skewed)
print("Skewness:", round(most_skewed_value, 3))

