# Exploratory Data Analysis – Part A

## 1. Five-number summaries

| Column | Min | Q1 | Median | Q3 | Max |
| --- | --- | --- | --- | --- | --- |
| order_value_inr | 95 | 245.0 | 311.0 | 429.0 | 8874 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 |
| actual_delivery_min | 13 | 39.0 | 49.0 | 59.0 | 290 |
| restaurant_rating | 2.5 | 3.8 | 4.1 | 4.4 | 5.0 |

## 2. IQR outlier counts

Outliers are identified using the 1.5 × IQR rule.

| Column | IQR outlier count |
| --- | --- |
| order_value_inr | 410 |
| delivery_distance_km | 105 |
| actual_delivery_min | 105 |
| restaurant_rating | 23 |

## 3. Skewness analysis

| Column | Skewness |
| --- | --- |
| order_value_inr | 12.594 |
| actual_delivery_min | 2.599 |
| refund_requested | 2.548 |
| avg_order_value_inr | 1.609 |
| delivery_distance_km | 1.065 |
| promised_eta_min | 0.908 |
| items_count | 0.592 |
| order_hour | -0.397 |
| customer_tenure_days | -0.268 |
| orders_last_90d | -0.257 |
| restaurant_rating | -0.144 |
| customer_age | -0.011 |

The most skewed numerical feature by absolute skewness is
`order_value_inr` with a skewness value of 12.594.

A strongly positive skew indicates a longer right tail, often caused
by a small number of unusually large observations. A negative skew
indicates a longer left tail. The distribution should be interpreted
alongside the five-number summary and outlier counts.

## 4. Correlation with refund_requested

Features are sorted by absolute correlation, from strongest to weakest.

| Numerical feature | Correlation with refund_requested |
| --- | --- |
| actual_delivery_min | 0.332 |
| restaurant_rating | -0.12 |
| order_hour | 0.078 |
| items_count | 0.05 |
| avg_order_value_inr | 0.037 |
| orders_last_90d | -0.036 |
| customer_tenure_days | -0.018 |
| delivery_distance_km | 0.016 |
| promised_eta_min | 0.014 |
| customer_age | -0.007 |
| order_value_inr | 0.003 |

Correlation indicates association, not causation.

## 5. Refund rate by city tier

| city_tier | Orders | Refund rate |
| --- | --- | --- |
| Metro | 3183 | 10.05% |
| Tier-2 | 817 | 13.10% |

## 6. Refund rate by payment mode

| payment_mode | Orders | Refund rate |
| --- | --- | --- |
| Card | 743 | 10.77% |
| Cash on Delivery | 694 | 12.10% |
| UPI | 2157 | 10.06% |
| Wallet | 406 | 11.33% |

## 7. Refund rate by weather

| weather | Orders | Refund rate |
| --- | --- | --- |
| Clear | 3230 | 9.72% |
| Rain | 770 | 14.68% |
