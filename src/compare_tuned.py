"""Compare original and tuned customer churn models."""

import pandas as pd

from sklearn.dummy import DummyClassifier

from src.data_prep import PROJECT_ROOT, load_config
from src.features import load_processed_data
from src.evaluate import load_model, evaluate_model


if __name__ == "__main__":
    config = load_config()

    # Load training and validation datasets
    X_train, y_train = load_processed_data(config, "train")
    X_val, y_val = load_processed_data(config, "validation")

    results = []

    # Train a majority-class baseline
    baseline = DummyClassifier(strategy="prior")

    baseline.fit(X_train[["tenure"]], y_train)

    baseline_metrics, _, _ = evaluate_model(
        baseline,
        X_val[["tenure"]],
        y_val,
        threshold=0.50
    )

    baseline_metrics["Model"] = "majority_baseline"

    results.append(baseline_metrics)

    # Define all trained models
    model_names = [
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
        "logistic_regression_tuned",
        "xgboost_tuned"
    ]

    # Evaluate every model on the same validation data
    for model_name in model_names:

        model = load_model(model_name, config)

        metrics, _, _ = evaluate_model(
            model,
            X_val,
            y_val,
            threshold=0.50
        )

        metrics["Model"] = model_name

        results.append(metrics)

    # Create comparison table
    comparison = pd.DataFrame(results).set_index("Model")

    # Rank models by average precision
    comparison = comparison.sort_values(
        "Average Precision",
        ascending=False
    )

    print("\nModel Performance Comparison:")
    print(comparison.round(4).to_string())

    # Save results
    comparison["Threshold"] = 0.50

    comparison.to_csv(
        PROJECT_ROOT / "reports/tuned_model_comparison.csv"
    )

    print("\nTuned model comparison saved successfully.")