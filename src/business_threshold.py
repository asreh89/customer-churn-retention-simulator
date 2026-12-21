"""Business-based classification threshold optimization."""

import pandas as pd

from src.data_prep import PROJECT_ROOT, load_config


def optimize_business_threshold(config):
    """Compare retention campaign outcomes across thresholds."""

    # Load threshold evaluation results
    results = pd.read_csv(
        PROJECT_ROOT / "reports/threshold_results.csv"
    )

    # Load business assumptions
    cost = config["business"]["campaign_cost"]
    success_rate = config["business"]["retention_success_rate"]
    customer_value = config["business"]["retained_customer_value"]

    # Calculate expected customers retained
    results["Expected Customers Retained"] = (
        results["True Positives"] * success_rate
    )

    # Calculate total campaign cost
    results["Campaign Cost"] = (
        results["Targeted Customers"] * cost
    )

    # Calculate expected contribution preserved
    results["Contribution Preserved"] = (
        results["Expected Customers Retained"] *
        customer_value
    )

    # Calculate net contribution
    results["Net Contribution"] = (
        results["Contribution Preserved"] -
        results["Campaign Cost"]
    )

    # Rank model-threshold combinations
    results = results.sort_values(
        ["Net Contribution", "Targeted Customers"],
        ascending=[False, True]
    )

    # Select best business threshold for each model
    best_results = results.drop_duplicates(
        subset="Model"
    )

    # Display results
    print("\nBest Business Thresholds:")

    print(
        best_results[
            [
                "Model",
                "Threshold",
                "Targeted Customers",
                "Expected Customers Retained",
                "Campaign Cost",
                "Net Contribution"
            ]
        ].round(2).to_string(index=False)
    )

    # Save results
    results.to_csv(
        PROJECT_ROOT / "reports/business_threshold_results.csv",
        index=False
    )

    best_results.to_csv(
        PROJECT_ROOT / "reports/best_business_thresholds.csv",
        index=False
    )

    # Compare against the no-campaign option
    if results.iloc[0]["Net Contribution"] <= 0:
        print("\nNo campaign is preferable under these assumptions.")
    else:
        print("\nBest Model:", results.iloc[0]["Model"])
        print("Best Threshold:", results.iloc[0]["Threshold"])

        print(
            "Expected Net Contribution: "
            f"${results.iloc[0]['Net Contribution']:,.2f}"
        )

    return best_results


if __name__ == "__main__":
    config = load_config()

    optimize_business_threshold(config)