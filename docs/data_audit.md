# Data Audit – Part A

## 1. Raw dataset overview

- Raw orders shape: (4080, 21)
- Fully duplicated rows: 80
- Cleaned orders shape: (4000, 22)
- Missing values after cleaning: 0
- Duplicate order IDs after cleaning: 0
- High-value orders flagged: 410

## 2. Column data types

| Column | Data type |
| --- | --- |
| order_id | str |
| customer_id | str |
| order_date | str |
| order_hour | int64 |
| city | str |
| city_tier | str |
| cuisine_category | str |
| membership_level | str |
| payment_mode | str |
| weather | str |
| items_count | int64 |
| order_value_inr | int64 |
| delivery_distance_km | float64 |
| promised_eta_min | int64 |
| actual_delivery_min | int64 |
| restaurant_rating | float64 |
| customer_age | float64 |
| customer_tenure_days | int64 |
| orders_last_90d | int64 |
| avg_order_value_inr | int64 |
| refund_requested | int64 |

## 3. Missing values in raw data

| Column | Missing count |
| --- | --- |
| order_id | 0 |
| customer_id | 0 |
| order_date | 0 |
| order_hour | 0 |
| city | 0 |
| city_tier | 0 |
| cuisine_category | 0 |
| membership_level | 0 |
| payment_mode | 0 |
| weather | 0 |
| items_count | 0 |
| order_value_inr | 0 |
| delivery_distance_km | 0 |
| promised_eta_min | 0 |
| actual_delivery_min | 0 |
| restaurant_rating | 169 |
| customer_age | 195 |
| customer_tenure_days | 0 |
| orders_last_90d | 0 |
| avg_order_value_inr | 0 |
| refund_requested | 0 |

## 4. Numeric descriptive statistics

| Statistic | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 | 3911.0 | 3885.0 | 4080.0 | 4080.0 | 4080.0 | 4080.0 |
| mean | 17.28 | 3.59 | 397.34 | 4.13 | 36.51 | 50.96 | 4.08 | 40.8 | 557.57 | 10.91 | 370.72 | 0.11 |
| std | 3.78 | 1.58 | 370.4 | 2.37 | 9.92 | 18.84 | 0.49 | 13.89 | 293.42 | 5.78 | 184.17 | 0.31 |
| min | 10.0 | 1.0 | 95.0 | 0.4 | 15.0 | 13.0 | 2.5 | 18.0 | 3.0 | 1.0 | 156.0 | 0.0 |
| 25% | 14.0 | 2.0 | 244.75 | 2.4 | 29.0 | 39.0 | 3.7 | 28.0 | 417.75 | 5.0 | 262.0 | 0.0 |
| 50% | 18.0 | 3.0 | 312.0 | 3.7 | 35.0 | 49.0 | 4.1 | 41.0 | 588.0 | 13.0 | 298.5 | 0.0 |
| 75% | 20.0 | 5.0 | 430.0 | 5.4 | 42.0 | 59.0 | 4.4 | 53.0 | 755.0 | 15.0 | 355.0 | 0.0 |
| max | 23.0 | 9.0 | 8874.0 | 14.0 | 80.0 | 290.0 | 5.0 | 65.0 | 1309.0 | 22.0 | 963.0 | 1.0 |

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

- Feature dataset shape: (4000, 40)
- Missing values: 0
- Distance band counts:

distance_band
Medium       1725
Short        1525
Long          654
Very Long      96
