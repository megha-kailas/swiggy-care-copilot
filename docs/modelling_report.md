# Refund Risk Modelling Report

## 1. Objective

Build a machine learning model to predict whether an order is likely to result in a refund request. The model supports customer-care prioritisation by identifying potentially risky orders.

## 2. Dataset and train-test split

The modelling dataset contains 4,000 cleaned orders and engineered features.

A stratified 80:20 train-test split was used.

| Dataset | No refund | Refund | Total |
|---|---:|---:|---:|
| Train | 2,858 | 342 | 3,200 |
| Test | 715 | 85 | 800 |

The refund class is the minority class. Therefore, accuracy alone is not sufficient to evaluate model performance.

The always-no-refund baseline achieves an accuracy of 89.375% (715/800), but it identifies none of the refund cases. This demonstrates why recall, F1, ROC-AUC and average precision are also important.

## 3. Models evaluated

Three baseline classifiers were evaluated:
- Logistic Regression
- Random Forest
- XGBoost

Five-fold stratified cross-validation was used.

### Cross-validation results

| Model | Training ROC AUC | CV ROC AUC Mean | CV ROC AUC Std | Train-CV Gap |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.794443 | 0.763216 | 0.021090 | 0.031227 |
| Random Forest | 0.999838 | 0.758449 | 0.018571 | 0.241389 |
| XGBoost | 0.981081 | 0.744390 | 0.021460 | 0.236691 |

Logistic Regression has the strongest baseline cross-validation ROC AUC and the smallest train-CV gap. The larger gaps for Random Forest and XGBoost indicate potential overfitting.

### Baseline test performance

| Model | Precision | Recall | F1 | ROC AUC | Average Precision |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.238298 | 0.658824 | 0.350000 | 0.791543 | 0.457001 |
| Random Forest | 0.666667 | 0.235294 | 0.347826 | 0.771288 | 0.451152 |
| XGBoost | 0.760000 | 0.223529 | 0.345455 | 0.754225 | 0.447287 |

Logistic Regression provides the highest recall among the baseline models. This is useful when identifying as many refund cases as possible is important.

## 4. Hyperparameter tuning

Random Forest was tuned over 9 parameter combinations. Its best parameters were:
- `max_depth = 14`
- `n_estimators = 150`
- Best CV average precision: 0.383124

XGBoost was tuned over 5 parameter combinations. Its best parameters were:
- `n_estimators = 50`
- `max_depth = 3`
- `learning_rate = 0.05`
- Best CV average precision: 0.402613

### Tuned model test performance

| Model | Precision | Recall | F1 | ROC AUC | Average Precision |
|---|---:|---:|---:|---:|---:|
| Tuned Random Forest | 0.760000 | 0.223529 | 0.345455 | 0.761530 | 0.447247 |
| Tuned XGBoost | 0.950000 | 0.223529 | 0.361905 | 0.791082 | 0.486215 |

Tuned XGBoost was selected as Model v2. It achieved the highest test average precision and F1 among the reported tuned models. Its precision is 0.95, although its recall is relatively low.

## 5. Model versioning

- **v1:** Logistic Regression baseline.
- **v2:** Tuned XGBoost.

Model v1 test ROC AUC is 0.791543 and F1 is 0.350000. Model v2 test ROC AUC is 0.791082 and F1 is 0.361905.

The v2 model has slightly lower ROC AUC but higher F1 and average precision. The model choice therefore considers the precision-recall trade-off rather than ROC AUC alone.

## 6. Threshold and business cost analysis

The configured business cost analysis uses false-positive and false-negative costs from the training experiment.

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 654 | 61 | 46 | 39 | 0.390000 | 0.458824 | 0.421622 | 6,435 |
| 0.30 | 695 | 20 | 59 | 26 | 0.565217 | 0.305882 | 0.396947 | 7,380 |
| 0.40 | 712 | 3 | 65 | 20 | 0.869565 | 0.235294 | 0.370370 | 7,845 |
| 0.50 | 714 | 1 | 66 | 19 | 0.950000 | 0.223529 | 0.361905 | 7,935 |

A threshold of 0.20 produced the lowest observed cost among the evaluated thresholds. This threshold is used in the prediction module.

At this threshold, the model identifies more refund cases than at higher thresholds, at the expense of more false positives.

### Threshold selection limitation

The threshold of 0.20 is selected from the tested candidates and the assumed false-positive and false-negative business costs. It is not a universally optimal threshold.

The cost values depend on the assumptions used in the experiment. Real operational costs may differ. The threshold should therefore be reviewed using labelled production data, business feedback and the impact of false positives and false negatives. A high-risk prediction should trigger review or prioritisation, not automatic refund rejection.

## 7. Feature importance

### Random Forest impurity importance

| Feature | Importance |
|---|---:|
| delay_ratio | 0.131080 |
| delay_min | 0.116369 |
| actual_delivery_min | 0.101508 |
| restaurant_rating | 0.062483 |
| order_value_inr | 0.052803 |
| value_per_item | 0.052300 |
| customer_tenure_days | 0.049676 |
| delivery_distance_km | 0.045871 |
| avg_order_value_inr | 0.045721 |
| promised_eta_min | 0.045487 |

### Permutation importance

The highest permutation importance values were:
- `delay_ratio`: 0.037453
- `restaurant_rating`: 0.027469
- `delay_min`: 0.016740
- `actual_delivery_min`: 0.006049

Delivery delay-related features and restaurant rating are important signals in the Random Forest analysis. Some features have negative permutation importance, meaning shuffling them did not reduce measured model performance in this evaluation.

## 8. Regularisation analysis

The L1 Logistic Regression model produced 6 zero coefficients out of 40. The L2 model produced 0 zero coefficients out of 40.

The L1 model removed or zeroed the following coefficients:
- `numeric__promised_eta_min`
- `numeric__cuisine_category_North Indian`
- `numeric__payment_mode_Wallet`
- `categorical__distance_band_Short`
- `categorical__segment_1`
- `categorical__segment_2`

This demonstrates the feature-selection effect of L1 regularisation.

## 9. Fairness analysis by city tier

| City tier | Sample size | Actual refunds | Predicted risky share | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Metro | 634 | 67 | 0.110410 | 0.447761 | 0.428571 |
| Tier-2 | 166 | 18 | 0.180723 | 0.500000 | 0.300000 |

Tier-2 has a higher observed recall but lower precision than Metro. The Tier-2 sample contains only 18 actual refunds, so these subgroup metrics should be interpreted cautiously. This analysis is a preliminary check, not proof of fairness.

## 10. K-Means evaluation

K-Means clustering was evaluated for values of K from 2 through 6 using inertia and silhouette score.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 1473.634 | 0.5337 |
| 3 | 465.906 | 0.7000 |
| 4 | 362.448 | 0.5825 |
| 5 | 305.233 | 0.5777 |
| 6 | 260.350 | 0.4919 |

K=3 was selected because it achieved the highest silhouette score of 0.7000 among the tested values. Although inertia decreases as K increases, the silhouette score indicates that three clusters provide the strongest separation among the tested configurations.

## 11. Customer segment profiles

The selected three-cluster solution produced the following profiles:

| Segment | Customers | Avg. orders in last 90 days | Avg. order value (INR) | Avg. tenure (days) | Refund rate | Segment description |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 366 | 2.221 | 325.948 | 60.986 | 0.114 | New / Low-Frequency Customers |
| 1 | 412 | 14.005 | 278.585 | 704.573 | 0.099 | Loyal Frequent Customers |
| 2 | 270 | 5.122 | 740.004 | 510.993 | 0.128 | Premium Customers |

Segment 0 represents relatively new customers with fewer recent orders and lower average order value. Segment 1 represents established, frequent customers. Segment 2 contains customers with the highest average order value.

These labels are descriptive interpretations of cluster profiles rather than predefined customer categories.

## 12. Confusion matrices

The following confusion matrices use the baseline model test predictions at the default classification threshold.

### Logistic Regression

| Actual / Predicted | No refund | Refund |
|---|---:|---:|
| No refund | 536 | 179 |
| Refund | 29 | 56 |

### Random Forest

| Actual / Predicted | No refund | Refund |
|---|---:|---:|
| No refund | 705 | 10 |
| Refund | 65 | 20 |

### XGBoost

| Actual / Predicted | No refund | Refund |
|---|---:|---:|
| No refund | 709 | 6 |
| Refund | 66 | 19 |

Logistic Regression identifies more actual refund cases but also produces more false positives. Random Forest and XGBoost have higher precision at the default threshold but miss more actual refund cases. This illustrates why model selection should consider the intended business use and the chosen threshold.

## 13. Random Forest out-of-bag evaluation

The Random Forest model produced an out-of-bag (OOB) score of 0.899375.

OOB evaluation estimates generalisation performance using observations not sampled in individual bootstrap training subsets. It provides an additional diagnostic for the Random Forest model.

The OOB score should not be interpreted as directly comparable to test ROC-AUC, F1 or average precision because it is a different evaluation measure. It also does not replace the held-out test evaluation.

## 14. Limitations

- The dataset is synthetic and may not represent real customer behaviour.
- Refund cases are a minority class.
- The selected threshold is based on the tested cost assumptions and threshold candidates.
- The tuned XGBoost model has relatively low recall at the default 0.50 threshold.
- City-tier subgroup results are based on limited sample sizes, particularly for Tier-2 refunds.
- Feature importance indicates association with model predictions, not causation.
- K-Means segment descriptions are interpretations of cluster statistics and should not be treated as customer identities.
- The OOB score is a supplementary Random Forest diagnostic, not a replacement for held-out test metrics.

## 15. Conclusion

The tuned XGBoost model is saved as Model v2, with Logistic Regression retained as Model v1. The selected prediction threshold is 0.20 based on the lowest observed business cost among the tested thresholds.

The prediction module supports both single-order and batch inference. Validation on 4,000 orders showed exact agreement between the single-order and batch probabilities for the tested comparison.

K-Means with three clusters produced the highest silhouette score among the evaluated cluster counts. The customer profiles provide descriptive segments that can support further customer-care analysis.

The model is intended to prioritise cases for review. It should not be used as the sole basis for denying a refund.
