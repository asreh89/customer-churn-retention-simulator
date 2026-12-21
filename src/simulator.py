"""Customer retention campaign simulation engine."""

import numpy as np

from src.data_prep import load_config
from src.features import load_processed_data
from src.evaluate import load_model


def simulate_campaign(
    probabilities,
    threshold,
    campaign_cost,
    retention_success_rate,
    retained_customer_value
):
    """Estimate retention campaign outcomes from churn probabilities."""

    # Convert probabilities to a numerical array
    probabilities = np.asarray(probabilities, dtype=float)

    # Validate predicted probabilities
    if probabilities.ndim != 1:
        raise ValueError("Probabilities must be a one-dimensional array.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probability values.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    # Validate business assumptions
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    if not 0 <= retention_success_rate <= 1:
        raise ValueError("Retention success rate must be between 0 and 1.")

    if not np.isfinite([campaign_cost, retained_customer_value]).all():
        raise ValueError("Business values must be finite.")

    if campaign_cost < 0 or retained_customer_value < 0:
        raise ValueError("Business values cannot be negative.")

    # Identify customers above classification threshold
    targeted_mask = probabilities >= threshold

    targeted_customers = int(targeted_mask.sum())

    # Estimate how many targeted customers would churn
    expected_churners = probabilities[targeted_mask].sum()

    # Estimate customers successfully retained
    expected_retained = (
        expected_churners * retention_success_rate
    )

    # Calculate campaign cost
    total_cost = targeted_customers * campaign_cost

    # Estimate contribution preserved
    contribution_preserved = (
        expected_retained * retained_customer_value
    )

    # Calculate net contribution
    net_contribution = contribution_preserved - total_cost

    # Calculate simulated ROI
    roi = (
        net_contribution / total_cost * 100
        if total_cost > 0 else None
    )

    # Return campaign results
    return {
        "Total Customers": len(probabilities),
        "Targeted Customers": targeted_customers,
        "Expected Churners Targeted": float(expected_churners),
        "Expected Customers Retained": float(expected_retained),
        "Campaign Cost": float(total_cost),
        "Contribution Preserved": float(contribution_preserved),
        "Net Contribution": float(net_contribution),
        "ROI (%)": roi
    }


if __name__ == "__main__":
    config = load_config()

    # Load model and validation data
    model = load_model(config["final_model"]["name"], config)

    X_val, _ = load_processed_data(config, "validation")

    # Generate churn probabilities
    probabilities = model.predict_proba(X_val)[:, 1]

    # Simulate retention campaign
    results = simulate_campaign(
        probabilities=probabilities,
        threshold=config["final_model"]["threshold"],
        campaign_cost=config["business"]["campaign_cost"],
        retention_success_rate=config["business"]["retention_success_rate"],
        retained_customer_value=config["business"]["retained_customer_value"]
    )

    print("\nCustomer Retention Simulation:")

    for name, value in results.items():
        if isinstance(value, float):
            print(f"{name}: {value:,.2f}")
        else:
            print(f"{name}: {value}")