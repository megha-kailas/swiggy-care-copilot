# Model Registry

## Model v1 — Logistic Regression

| Field | Value |
|---|---|
| Artifact | `models/model_v1.pkl` |
| Model type | Logistic Regression pipeline |
| Training data | `data/processed/orders_model.csv` |
| Test ROC AUC | 0.791543 |
| Test F1 | 0.350000 |
| Date recorded | 2026-12-20 |
| Key parameters | `C=1.0`, `class_weight=balanced`, `penalty=l2`, `solver=lbfgs`, `max_iter=1000`, `random_state=42` |

## Model v2 — Tuned XGBoost

| Field | Value |
|---|---|
| Artifact | `models/model_v2.pkl` |
| Model type | Tuned XGBoost pipeline |
| Training data | `data/processed/orders_model.csv` |
| Test ROC AUC | 0.791082 |
| Test F1 | 0.361905 |
| Test Average Precision | 0.486215 |
| Best CV Average Precision | 0.402613 |
| Date recorded | 2026-12-20 |
| Key parameters | `n_estimators=50`, `max_depth=3`, `learning_rate=0.05`, `colsample_bytree=0.8`, `subsample=0.8`, `random_state=42` |

## Selection rationale

Model v2 is selected for inference because it has higher test F1 and average precision than Model v1. Model v1 has a marginally higher test ROC AUC. Both artifacts are retained for comparison and reproducibility.

## Inference configuration

- Selected model: `v2`
- Refund-risk threshold: `0.20`
- Prediction module: `src/predict.py`
- Supported inference: single order and batch CSV
