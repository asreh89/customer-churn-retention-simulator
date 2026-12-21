"""SHAP model explainability for customer churn prediction."""

import numpy as np
import shap
import matplotlib.pyplot as plt

from src.data_prep import PROJECT_ROOT, load_config
from src.features import load_processed_data
from src.evaluate import load_model


if __name__ == "__main__":
    config = load_config()

    # Load selected trained model
    model_name = config["final_model"]["name"]
    model = load_model(model_name, config)

    # Extract preprocessing and classification components
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # Load training and validation datasets
    X_train, _ = load_processed_data(config, "train")
    X_val, _ = load_processed_data(config, "validation")

    # Select reproducible samples for explanation
    background = X_train.sample(
        n=100,
        random_state=42
    )

    X_sample = X_val.sample(
        n=200,
        random_state=42
    )

    # Transform data using the fitted preprocessor
    background_processed = preprocessor.transform(background)
    X_processed = preprocessor.transform(X_sample)

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Create SHAP explainer
    explainer = shap.TreeExplainer(
        classifier,
        data=background_processed,
        feature_perturbation="interventional",
        model_output="raw"
    )

    # Calculate SHAP values
    shap_values = explainer.shap_values(X_processed)

    # Handle different binary classification output formats
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    elif np.ndim(shap_values) == 3:
        shap_values = shap_values[:, :, 1]

    # Generate global feature importance chart
    shap.summary_plot(
        shap_values,
        X_processed,
        feature_names=feature_names,
        plot_type="bar",
        max_display=15,
        show=False
    )

    plt.title("SHAP Global Feature Importance")
    plt.tight_layout()

    # Save visualization
    output_dir = PROJECT_ROOT / config["reports"]["figures_dir"]

    plt.savefig(
        output_dir / "shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("SHAP feature importance analysis completed.")

        # Generate SHAP beeswarm plot
    shap.summary_plot(
        shap_values,
        X_processed,
        feature_names=feature_names,
        max_display=15,
        show=False
    )

    plt.title("SHAP Feature Impact on Customer Churn")
    plt.tight_layout()

    # Save beeswarm visualization
    plt.savefig(
        output_dir / "shap_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

        # Calculate churn probabilities for sampled customers
    probabilities = model.predict_proba(X_sample)[:, 1]

    # Select the customer with the highest predicted risk
    customer_index = int(np.argmax(probabilities))

    print(
        "\nSelected customer churn probability:",
        f"{probabilities[customer_index]:.2%}"
    )

    # Create local SHAP explanation
    base_value = float(
        np.asarray(explainer.expected_value).reshape(-1)[-1]
    )

    customer_explanation = shap.Explanation(
        values=shap_values[customer_index],
        base_values=base_value,
        data=X_processed[customer_index],
        feature_names=feature_names
    )

    # Generate waterfall plot
    shap.plots.waterfall(
        customer_explanation,
        max_display=12,
        show=False
    )

    plt.tight_layout()

    # Save local explanation
    plt.savefig(
        output_dir / "shap_customer_waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()