"""Part B: Refund-risk modelling, tuning, evaluation and versioning."""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV,
    RandomizedSearchCV,
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier


warnings.filterwarnings("ignore")

ROOT = Path.cwd()
DATA_FILE = ROOT / "data" / "processed" / "orders_model.csv"
MODEL_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"

MODEL_DIR.mkdir(exist_ok=True)
DOCS_DIR.mkdir(exist_ok=True)

TARGET = "refund_requested"
RANDOM_STATE = 42
RISK_THRESHOLD = 0.2

# These columns identify an order/customer or contain information
# unsuitable for the model. The target is kept separately.
DROP_COLUMNS = [
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "membership_level",
    TARGET,
]


def make_preprocessor(X):
    """Build preprocessing using training data columns only."""

    categorical_columns = [
        col for col in ["distance_band", "segment"]
        if col in X.columns
    ]

    numeric_columns = [
        col for col in X.columns
        if col not in categorical_columns
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])

    return preprocessor


def make_pipeline(X, classifier):
    return Pipeline([
        ("preprocessor", make_preprocessor(X)),
        ("classifier", classifier),
    ])


def calculate_metrics(model, X, y):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "Precision": precision_score(y, predictions, zero_division=0),
        "Recall": recall_score(y, predictions, zero_division=0),
        "F1": f1_score(y, predictions, zero_division=0),
        "ROC AUC": roc_auc_score(y, probabilities),
        "Average Precision": average_precision_score(y, probabilities),
    }


def confusion_counts(y, predictions):
    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return int(tn), int(fp), int(fn), int(tp)


def main():

    print("Loading modelling dataset...")
    df = pd.read_csv(DATA_FILE)

    if TARGET not in df.columns:
        raise ValueError(f"Missing target column: {TARGET}")

    if len(df) != 4000:
        raise ValueError(f"Expected 4000 rows, found {len(df)}")

    y = df[TARGET].astype(int)
    X = df.drop(columns=DROP_COLUMNS, errors="ignore")

    # Retain the original city-tier columns for the fairness analysis.
    fairness_city = pd.Series(
        np.where(
            df["city_tier_Tier-2"].eq(1),
            "Tier-2",
            "Metro",
        ),
        index=df.index,
        name="city_tier",
    )

    X_train, X_test, y_train, y_test, city_train, city_test = (
        train_test_split(
            X,
            y,
            fairness_city,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y,
        )
    )

    print("\nDataset split")
    print("Training:", X_train.shape)
    print("Testing:", X_test.shape)
    print("Training class counts:")
    print(y_train.value_counts().sort_index().to_dict())
    print("Testing class counts:")
    print(y_test.value_counts().sort_index().to_dict())

    split_table = pd.DataFrame([
        {
            "Dataset": "Train",
            "No refund": int((y_train == 0).sum()),
            "Refund": int((y_train == 1).sum()),
            "Total": len(y_train),
        },
        {
            "Dataset": "Test",
            "No refund": int((y_test == 0).sum()),
            "Refund": int((y_test == 1).sum()),
            "Total": len(y_test),
        },
    ])
    split_table.to_csv(DOCS_DIR / "split_counts.csv", index=False)

    # Task 3: Always predict no refund.
    baseline_predictions = np.zeros(len(y_test), dtype=int)
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)

    print("\nAlways-no-refund baseline accuracy:",
          round(baseline_accuracy, 4))

    # Task 3 and 4: Untuned models.
    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            oob_score=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fitted_models = {}
    comparison_rows = []
    cv_rows = []
    confusion_rows = []

    print("\nTraining untuned models and running 5-fold CV...")

    for name, classifier in models.items():

        pipeline = make_pipeline(X_train, classifier)

        cv_result = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            return_train_score=True,
            n_jobs=1,
        )

        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

        metrics = calculate_metrics(pipeline, X_test, y_test)

        train_auc = cv_result["train_score"].mean()
        cv_auc = cv_result["test_score"].mean()
        cv_std = cv_result["test_score"].std()

        comparison_rows.append({
            "Model": name,
            **metrics,
            "Training ROC AUC": train_auc,
            "CV ROC AUC Mean": cv_auc,
            "CV ROC AUC Std": cv_std,
            "Train-CV Gap": train_auc - cv_auc,
        })

        cv_rows.append({
            "Model": name,
            "Training ROC AUC": train_auc,
            "CV ROC AUC Mean": cv_auc,
            "CV ROC AUC Std": cv_std,
            "Train-CV Gap": train_auc - cv_auc,
        })

        predictions = pipeline.predict(X_test)
        tn, fp, fn, tp = confusion_counts(y_test, predictions)

        confusion_rows.append({
            "Model": name,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        })

        print(
            name,
            "| Test ROC AUC:", round(metrics["ROC AUC"], 4),
            "| CV ROC AUC:", round(cv_auc, 4),
            "| Train-CV gap:", round(train_auc - cv_auc, 4),
        )

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(DOCS_DIR / "model_comparison.csv", index=False)

    pd.DataFrame(cv_rows).to_csv(
        DOCS_DIR / "cross_validation_results.csv",
        index=False,
    )

    pd.DataFrame(confusion_rows).to_csv(
        DOCS_DIR / "model_confusion_matrices.csv",
        index=False,
    )

    # Best untuned baseline: highest mean CV ROC AUC.
    best_baseline_name = (
        comparison.sort_values("CV ROC AUC Mean", ascending=False)
        .iloc[0]["Model"]
    )

    model_v1 = fitted_models[best_baseline_name]

    print("\nBest untuned baseline:", best_baseline_name)

    # Task 5: Tune Random Forest using 3 x 3 = 9 combinations.
    print("\nTuning Random Forest...")

    rf_pipeline = make_pipeline(
        X_train,
        RandomForestClassifier(
            class_weight="balanced",
            oob_score=True,
            random_state=RANDOM_STATE,
            min_samples_split=5,
            min_samples_leaf=2,
            n_jobs=-1,
        ),
    )

    rf_grid = {
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [6, 10, 14],
    }

    rf_search = GridSearchCV(
        rf_pipeline,
        param_grid=rf_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        refit=True,
    )

    rf_search.fit(X_train, y_train)
    tuned_rf = rf_search.best_estimator_

    # Task 5: Tune XGBoost with fixed n_iter=5.
    print("\nTuning XGBoost...")

    xgb_pipeline = make_pipeline(
        X_train,
        XGBClassifier(
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=1,
        ),
    )

    xgb_parameters = {
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [3, 4, 5],
        "classifier__learning_rate": [0.01, 0.05, 0.1],
    }

    xgb_search = RandomizedSearchCV(
        xgb_pipeline,
        param_distributions=xgb_parameters,
        n_iter=5,
        scoring="average_precision",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=True,
    )

    xgb_search.fit(X_train, y_train)
    tuned_xgb = xgb_search.best_estimator_

    tuned_candidates = {
        "Tuned Random Forest": tuned_rf,
        "Tuned XGBoost": tuned_xgb,
    }

    tuning_rows = []
    tuned_test_rows = []

    for name, search, estimator in [
        ("Tuned Random Forest", rf_search, tuned_rf),
        ("Tuned XGBoost", xgb_search, tuned_xgb),
    ]:

        metrics = calculate_metrics(estimator, X_test, y_test)

        tuning_rows.append({
            "Model": name,
            "Evaluated combinations": (
                len(rf_search.cv_results_["params"])
                if name == "Tuned Random Forest"
                else len(xgb_search.cv_results_["params"])
            ),
            "Best parameters": str(search.best_params_),
            "Best CV average precision": search.best_score_,
        })

        tuned_test_rows.append({
            "Model": name,
            **metrics,
        })

        print("\n", name)
        print("Best parameters:", search.best_params_)
        print("Best CV average precision:", round(search.best_score_, 4))
        print("Test metrics:", metrics)

    pd.DataFrame(tuning_rows).to_csv(
        DOCS_DIR / "tuning_summary.csv",
        index=False,
    )

    pd.DataFrame(tuned_test_rows).to_csv(
        DOCS_DIR / "tuned_model_test_metrics.csv",
        index=False,
    )

    # Champion selected using CV average precision, not test metrics.
    if rf_search.best_score_ >= xgb_search.best_score_:
        champion_name = "Tuned Random Forest"
        champion = tuned_rf
        champion_cv_score = rf_search.best_score_
    else:
        champion_name = "Tuned XGBoost"
        champion = tuned_xgb
        champion_cv_score = xgb_search.best_score_

    print("\nChampion:", champion_name)
    print("Champion CV average precision:", champion_cv_score)

    # Save model versions.
    joblib.dump(model_v1, MODEL_DIR / "model_v1.pkl")
    joblib.dump(champion, MODEL_DIR / "model_v2.pkl")

    # Task 6: Threshold and cost analysis.
    probabilities = champion.predict_proba(X_test)[:, 1]

    threshold_rows = []

    for threshold in [0.2, 0.3, 0.4, 0.5]:

        predictions = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_counts(y_test, predictions)

        cost = (fp * 15) + (fn * 120)

        threshold_rows.append({
            "Threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "Cost INR": cost,
        })

    threshold_table = pd.DataFrame(threshold_rows)
    threshold_table.to_csv(
        DOCS_DIR / "threshold_cost_analysis.csv",
        index=False,
    )

    print("\nThreshold and cost analysis:")
    print(threshold_table.round(4).to_string(index=False))

    cheapest = threshold_table.sort_values(
        "Cost INR"
    ).iloc[0]

    selected_threshold = float(cheapest["Threshold"])

    print("\nCheapest threshold:", selected_threshold)
    print("Cost INR:", int(cheapest["Cost INR"]))

    # Task 7: L1 and L2 regularisation.
    print("\nL1/L2 regularisation analysis...")

    l2_pipeline = make_pipeline(
        X_train,
        LogisticRegression(
            penalty="l2",
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    )

    l1_pipeline = make_pipeline(
        X_train,
        LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    )

    l2_pipeline.fit(X_train, y_train)
    l1_pipeline.fit(X_train, y_train)

    feature_names = (
        l1_pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    l1_coefficients = l1_pipeline.named_steps[
        "classifier"
    ].coef_[0]

    l2_coefficients = l2_pipeline.named_steps[
        "classifier"
    ].coef_[0]

    l1_zero_features = feature_names[
        np.isclose(l1_coefficients, 0.0)
    ].tolist()

    regularisation_table = pd.DataFrame([
        {
            "Penalty": "L1",
            "Solver": "liblinear",
            "Total coefficients": len(l1_coefficients),
            "Zero coefficients": int(
                np.isclose(l1_coefficients, 0.0).sum()
            ),
            "Removed features": ", ".join(l1_zero_features),
        },
        {
            "Penalty": "L2",
            "Solver": "lbfgs",
            "Total coefficients": len(l2_coefficients),
            "Zero coefficients": int(
                np.isclose(l2_coefficients, 0.0).sum()
            ),
            "Removed features": "",
        },
    ])

    regularisation_table.to_csv(
        DOCS_DIR / "regularisation_comparison.csv",
        index=False,
    )

    # Task 7: Random Forest impurity importance.
    rf_classifier = tuned_rf.named_steps["classifier"]
    rf_feature_names = (
        tuned_rf.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    # Aggregate one-hot columns back to their original feature.
    impurity = pd.DataFrame({
        "Transformed feature": rf_feature_names,
        "Importance": rf_classifier.feature_importances_,
    })

    def original_feature(name):
        name = name.split("__", 1)[-1]
        if name.startswith("distance_band_"):
            return "distance_band"
        if name.startswith("segment_"):
            return "segment"
        return name

    impurity["Feature"] = impurity[
        "Transformed feature"
    ].map(original_feature)

    impurity_aggregated = (
        impurity.groupby("Feature")["Importance"]
        .sum()
        .sort_values(ascending=False)
    )

    top_ten_features = impurity_aggregated.head(10).index.tolist()

    impurity_top10 = (
        impurity_aggregated.head(10)
        .rename("Importance")
        .reset_index()
    )

    impurity_top10.to_csv(
        DOCS_DIR / "rf_impurity_importance_top10.csv",
        index=False,
    )

    # OOB score from the tuned Random Forest.
    oob_score = rf_classifier.oob_score_
    print("\nTuned Random Forest OOB score:", round(oob_score, 4))

    # Permutation importance on the test set, same original top 10 features.
    print("\nCalculating permutation importance...")

    permutation = permutation_importance(
        tuned_rf,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    permutation_table = pd.DataFrame({
        "Feature": X_test.columns,
        "Permutation Mean": permutation.importances_mean,
        "Permutation Std": permutation.importances_std,
    })

    permutation_top10 = (
        permutation_table[
            permutation_table["Feature"].isin(top_ten_features)
        ]
        .sort_values("Permutation Mean", ascending=False)
    )

    permutation_top10.to_csv(
        DOCS_DIR / "rf_permutation_importance_top10.csv",
        index=False,
    )

    # Task 8: Fairness analysis using champion and selected threshold.
    fairness_predictions = (
        probabilities >= selected_threshold
    ).astype(int)

    fairness_rows = []

    for group in ["Metro", "Tier-2"]:

        mask = city_test.eq(group).to_numpy()

        y_group = y_test.to_numpy()[mask]
        pred_group = fairness_predictions[mask]

        tn, fp, fn, tp = confusion_counts(
            y_group,
            pred_group,
        )

        fairness_rows.append({
            "City tier": group,
            "Sample size": int(mask.sum()),
            "Actual refunds": int(y_group.sum()),
            "Predicted risky share": float(pred_group.mean()),
            "Recall": recall_score(
                y_group, pred_group, zero_division=0
            ),
            "Precision": precision_score(
                y_group, pred_group, zero_division=0
            ),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        })

    fairness_table = pd.DataFrame(fairness_rows)

    fairness_table.to_csv(
        DOCS_DIR / "fairness_analysis.csv",
        index=False,
    )

    print("\nFairness analysis:")
    print(fairness_table.round(4).to_string(index=False))

    # Record absolute group gaps.
    gap_columns = [
        "Predicted risky share",
        "Recall",
        "Precision",
    ]

    fairness_gaps = {
        column: float(
            abs(
                fairness_table.loc[0, column]
                - fairness_table.loc[1, column]
            )
        )
        for column in gap_columns
    }

    # Registry with actual test metrics.
    v1_metrics = calculate_metrics(model_v1, X_test, y_test)
    v2_metrics = calculate_metrics(champion, X_test, y_test)

    registry = pd.DataFrame([
        {
            "Version": "v1",
            "File": "model_v1.pkl",
            "Training data": "data/processed/orders_model.csv",
            "Model type": best_baseline_name,
            "Key hyperparameters": str(
                model_v1.named_steps["classifier"].get_params()
            ),
            "Test ROC AUC": v1_metrics["ROC AUC"],
            "Test F1": v1_metrics["F1"],
            "Date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        },
        {
            "Version": "v2",
            "File": "model_v2.pkl",
            "Training data": "data/processed/orders_model.csv",
            "Model type": champion_name,
            "Key hyperparameters": str(
                champion.named_steps["classifier"].get_params()
            ),
            "Test ROC AUC": v2_metrics["ROC AUC"],
            "Test F1": v2_metrics["F1"],
            "Date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        },
    ])

    registry.to_csv(
        DOCS_DIR / "model_registry.csv",
        index=False,
    )

    # Save all key metadata for the final Markdown report.
    summary = {
        "baseline_accuracy": float(baseline_accuracy),
        "best_untuned_model": best_baseline_name,
        "champion": champion_name,
        "champion_cv_average_precision": float(champion_cv_score),
        "risk_threshold": selected_threshold,
        "rf_oob_score": float(oob_score),
        "fairness_absolute_gaps": fairness_gaps,
        "l1_zero_features": l1_zero_features,
        "rf_best_params": rf_search.best_params_,
        "rf_best_cv_average_precision": float(rf_search.best_score_),
        "xgb_best_params": xgb_search.best_params_,
        "xgb_best_cv_average_precision": float(xgb_search.best_score_),
        "threshold_cost_table": threshold_table.to_dict(
            orient="records"
        ),
    }

    with open(
        DOCS_DIR / "modelling_results.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2, default=str)

    print("\nSaved model_v1.pkl and model_v2.pkl")
    print("Saved modelling tables and modelling_results.json")
    print("\nPart B training workflow completed.")


if __name__ == "__main__":
    main()
