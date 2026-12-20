# Customer Segmentation Report

## K-Means Evaluation

K-Means was evaluated for K values from 2 to 6 using standardized customer-level features and random_state=42.

| K | Inertia | Silhouette Score |
|---|---:|---:|
| 2 | 1473.634 | 0.5337 |
| 3 | 465.906 | 0.7000 |
| 4 | 362.448 | 0.5825 |
| 5 | 305.233 | 0.5777 |
| 6 | 260.350 | 0.4919 |

### Selected K = 3

K=3 was selected because it achieved the highest silhouette score of 0.7000, indicating the strongest cluster separation among the tested values. Inertia also decreased substantially from 1473.634 at K=2 to 465.906 at K=3. Additional clusters reduced silhouette scores.

## Customer Segment Profiles

| Segment | Customers | Orders Last 90 Days | Average Order Value (INR) | Customer Tenure (Days) | Refund Rate |
|---|---:|---:|---:|---:|---:|
| 0 | 366 | 2.344 | 326.399 | 61.707 | 11.4% |
| 1 | 412 | 14.664 | 278.550 | 701.584 | 9.9% |
| 2 | 270 | 5.368 | 743.799 | 499.356 | 12.8% |

## Business Interpretation

- Segment 0 – New / Low-Frequency Customers: Customers with low recent order frequency and short tenure.
- Segment 1 – Loyal Frequent Customers: Long-tenure customers with the highest recent ordering frequency.
- Segment 2 – Premium Customers: Customers with the highest average order value.

Premium customers show the highest observed refund rate (12.8%), while loyal frequent customers show the lowest (9.9%). These are descriptive differences and should not be interpreted as causal relationships.
