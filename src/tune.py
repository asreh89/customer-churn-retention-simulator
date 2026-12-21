"""Hyperparameter optimization for customer churn models."""

import pandas as pd

from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.data_prep import PROJECT_ROOT, load_config
from src.features import load_processed_data, build_preprocessor
from src.train import save_model


def tune_logistic_regression(X_train, y_train, config):
    """Optimize Logistic Regression using cross-validation."""

    # Build complete machine learning pipeline
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Define hyperparameter search space
    param_grid = {
    "classifier__alpha": [
        1000.0,
        100.0,
        10.0,
        1.0,
        0.1,
        0.01
    ]
}

    # Configure stratified cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=config["project"]["random_state"]
    )

    # Configure hyperparameter search
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring={
            "roc_auc": "roc_auc",
            "average_precision": "average_precision"
        },
        refit="average_precision",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    # Run optimization
    print("\nTuning Logistic Regression...")

    search.fit(X_train, y_train)

    # Display best parameters
    print("\nBest Parameters:")
    print(search.best_params_)

    print(
        f"Best CV Average Precision: "
        f"{search.best_score_:.4f}"
    )

    # Save cross-validation results
    results = pd.DataFrame(search.cv_results_)

    results.to_csv(
        PROJECT_ROOT / "reports/logistic_regression_cv.csv",
        index=False
    )

    return search.best_estimator_
def tune_xgboost(X_train, y_train, config):
    """Optimize XGBoost using randomized cross-validation."""

    random_state = config["project"]["random_state"]

    # Build complete machine learning pipeline
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1
        ))
    ])

    # Define hyperparameter search space
    param_distributions = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [2, 3, 4, 5],
        "classifier__learning_rate": [0.025, 0.05, 0.1],
        "classifier__min_child_weight": [1, 3, 5],
        "classifier__subsample": [0.8, 1.0],
        "classifier__colsample_bytree": [0.8, 1.0],
        "classifier__reg_lambda": [1, 3, 5]
    }

    # Configure stratified cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )

    # Configure randomized search
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=12,
        scoring={
            "roc_auc": "roc_auc",
            "average_precision": "average_precision"
        },
        refit="average_precision",
        cv=cv,
        random_state=random_state,
        n_jobs=4,
        verbose=1
    )

    # Run hyperparameter optimization
    print("\nTuning XGBoost...")

    search.fit(X_train, y_train)

    # Display best results
    print("\nBest XGBoost Parameters:")

    for parameter, value in search.best_params_.items():
        print(f"{parameter}: {value}")

    print(
        f"Best CV Average Precision: "
        f"{search.best_score_:.4f}"
    )

    # Save cross-validation results
    results = pd.DataFrame(search.cv_results_)

    results.to_csv(
        PROJECT_ROOT / "reports/xgboost_cv.csv",
        index=False
    )

    return search.best_estimator_

if __name__ == "__main__":
    config = load_config()

    # Load training data only
    X_train, y_train = load_processed_data(
        config, "train"
    )

    # Tune Logistic Regression
    best_model = tune_logistic_regression(
        X_train, y_train, config
    )

    # Save optimized model without replacing the original
    save_model(
        best_model,
        "logistic_regression_tuned",
        config
    )
        # Tune XGBoost
    best_xgb_model = tune_xgboost(
        X_train, y_train, config
    )

    # Save optimized XGBoost model
    save_model(
        best_xgb_model,
        "xgboost_tuned",
        config
    )