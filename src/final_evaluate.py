"""Final evaluation of the selected customer churn model."""

import pandas as pd

from sklearn.metrics import confusion_matrix, classification_report

from src.data_prep import PROJECT_ROOT, load_config
from src.features import load_processed_data
from src.evaluate import (
    load_model,
    evaluate_model,
    plot_confusion_matrix
)


if __name__ == "__main__":
    config = load_config()

    # Load the reserved test dataset
    X_test, y_test = load_processed_data(config, "test")

    # Load locked model settings
    model_name = config["final_model"]["name"]
    threshold = config["final_model"]["threshold"]

    # Load selected trained model
    model = load_model(model_name, config)

    # Evaluate the selected model
    metrics, y_pred, y_prob = evaluate_model(
        model,
        X_test,
        y_test,
        threshold
    )

    print("\nFinal Test Performance:")
    print("Selected model:", model_name)
    print("Classification threshold:", threshold)

    print(pd.Series(metrics).round(4))

    # Calculate confusion matrix values
    tn, fp, fn, tp = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ).ravel()

    # Display classification report
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["No Churn", "Churn"],
        zero_division=0
    ))

    # Load business assumptions
    cost = config["business"]["campaign_cost"]
    success_rate = config["business"]["retention_success_rate"]
    customer_value = config["business"]["retained_customer_value"]

    # Calculate simulated business outcomes
    targeted = int(tp + fp)
    expected_retained = tp * success_rate
    campaign_cost = targeted * cost
    contribution_preserved = expected_retained * customer_value

    net_contribution = (
        contribution_preserved - campaign_cost
    )

    roi = (
        net_contribution / campaign_cost * 100
        if campaign_cost > 0 else None
    )

    # Store final results
    results = {
        "Model": model_name,
        "Threshold": threshold,
        "Test Customers": len(y_test),
        **metrics,
        "True Positives": tp,
        "False Positives": fp,
        "True Negatives": tn,
        "False Negatives": fn,
        "Targeted Customers": targeted,
        "Expected Customers Retained": expected_retained,
        "Campaign Cost": campaign_cost,
        "Contribution Preserved": contribution_preserved,
        "Net Contribution": net_contribution,
        "ROI (%)": roi
    }

    # Save final test results
    pd.DataFrame([results]).to_csv(
        PROJECT_ROOT / "reports/final_test_results.csv",
        index=False
    )

    # Display simulated campaign outcomes
    print("\nFinal Test Business Simulation:")

    print("Targeted customers:", targeted)
    print("Expected customers retained:", expected_retained)
    print(f"Campaign cost: ${campaign_cost:,.2f}")

    print(
        f"Contribution preserved: "
        f"${contribution_preserved:,.2f}"
    )

    print(f"Net contribution: ${net_contribution:,.2f}")

    if roi is not None:
        print(f"Simulated ROI: {roi:.2f}%")

    # Generate final confusion matrix
    plot_confusion_matrix(
        y_test,
        y_pred,
        "LightGBM Final Test",
        config
    )