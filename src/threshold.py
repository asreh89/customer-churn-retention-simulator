"""Classification threshold optimization for churn prediction."""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.data_prep import PROJECT_ROOT, load_config
from src.features import load_processed_data
from src.evaluate import load_model


def evaluate_thresholds(model, X, y, model_name):
    """Evaluate classification performance across thresholds."""

    # Predict churn probabilities once
    y_prob = model.predict_proba(X)[:, 1]

    # Test thresholds from 0.05 to 0.95
    thresholds = np.linspace(0.05, 0.95, 91)

    results = []

    for threshold in thresholds:

        # Generate predictions
        y_pred = (y_prob >= threshold).astype(int)

        # Calculate confusion matrix values
        tn, fp, fn, tp = confusion_matrix(
            y, y_pred, labels=[0, 1]
        ).ravel()

        # Calculate performance metrics
        results.append({
            "Model": model_name,
            "Threshold": round(threshold, 2),
            "Accuracy": accuracy_score(y, y_pred),
            "Precision": precision_score(
                y, y_pred, zero_division=0
            ),
            "Recall": recall_score(
                y, y_pred, zero_division=0
            ),
            "F1 Score": f1_score(
                y, y_pred, zero_division=0
            ),
            "True Positives": tp,
            "False Positives": fp,
            "True Negatives": tn,
            "False Negatives": fn,
            "Targeted Customers": tp + fp
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    config = load_config()

    # Load validation data only
    X_val, y_val = load_processed_data(
        config, "validation"
    )

    # Define candidate models
    model_names = [
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
        "logistic_regression_tuned",
        "xgboost_tuned"
    ]

    all_results = []

    # Evaluate thresholds for each model
    for model_name in model_names:

        print(f"Optimizing threshold: {model_name}")

        model = load_model(model_name, config)

        results = evaluate_thresholds(
            model, X_val, y_val, model_name
        )

        all_results.append(results)

    # Combine results
    threshold_results = pd.concat(
        all_results, ignore_index=True
    )

    # Select best F1-score threshold for each model
    best_thresholds = (
        threshold_results
        .sort_values(
            ["F1 Score", "Precision", "Threshold"],
            ascending=[False, False, False]
        )
        .drop_duplicates(subset="Model")
    )

    # Display best thresholds
    print("\nBest Thresholds by F1 Score:")

    print(
        best_thresholds[
            [
                "Model",
                "Threshold",
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ]
        ].round(4).to_string(index=False)
    )

    # Save complete results
    threshold_results.to_csv(
        PROJECT_ROOT / "reports/threshold_results.csv",
        index=False
    )

    # Save best threshold for each model
    best_thresholds.to_csv(
        PROJECT_ROOT / "reports/best_thresholds.csv",
        index=False
    )

    print("\nThreshold optimization completed.")