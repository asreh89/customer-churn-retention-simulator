"""Model evaluation for customer churn prediction."""

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.metrics import confusion_matrix
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report
)

from src.data_prep import PROJECT_ROOT, load_config
from src.features import load_processed_data


def load_model(model_name, config):
    """Load a locally trained machine learning pipeline."""

    model_path = (
        PROJECT_ROOT /
        config["model"]["output_dir"] /
        f"{model_name}.joblib"
    )

    return joblib.load(model_path)


def evaluate_model(model, X, y, threshold=0.50):
    """Evaluate classification performance."""

    # Predict churn probabilities
    y_prob = model.predict_proba(X)[:, 1]

    # Convert probabilities into class predictions
    y_pred = (y_prob >= threshold).astype(int)

    # Calculate evaluation metrics
    metrics = {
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
        "ROC-AUC": roc_auc_score(y, y_prob),
        "Average Precision": average_precision_score(y, y_prob)
    }

    return metrics, y_pred, y_prob

def plot_confusion_matrix(y, y_pred, model_name, config):
    """Create and save a confusion matrix visualization."""

    # Calculate confusion matrix
    cm = confusion_matrix(y, y_pred, labels=[0, 1])

    # Create heatmap
    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"]
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    # Define output directory
    output_dir = PROJECT_ROOT / config["reports"]["figures_dir"]

    output_dir.mkdir(parents=True, exist_ok=True)

    file_name = (
        model_name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    # Save visualization
    plt.savefig(
        output_dir / file_name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    return cm
def train_lightgbm(X_train, y_train, config):
    """Train a LightGBM classification pipeline."""

    # Build preprocessing pipeline
    preprocessor = build_preprocessor(X_train)

    # Initialize LightGBM classifier
    classifier = LGBMClassifier(
        objective="binary",
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        num_leaves=7,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=config["project"]["random_state"],
        n_jobs=-1,
        verbosity=-1
    )

    # Combine preprocessing and classification
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # Train the complete pipeline
    print("\nTraining LightGBM...")

    model.fit(X_train, y_train)

    print("LightGBM training completed.")

    return model
def plot_model_curves(y, probabilities, config):
    """Compare ROC and precision-recall curves across models."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Generate curves for each model
    for model_name, y_prob in probabilities.items():

        # Format model name
        label = model_name.replace("_", " ").title()

        # Calculate ROC curve
        fpr, tpr, _ = roc_curve(y, y_prob)
        roc_auc = roc_auc_score(y, y_prob)

        axes[0].plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{label} (AUC={roc_auc:.3f})"
        )

        # Calculate Precision-Recall curve
        precision, recall, _ = precision_recall_curve(
            y, y_prob
        )

        ap = average_precision_score(y, y_prob)

        axes[1].plot(
            recall,
            precision,
            linewidth=2,
            label=f"{label} (AP={ap:.3f})"
        )

    # ROC baseline
    axes[0].plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random baseline"
    )

    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    # Precision-Recall baseline
    axes[1].axhline(
        y=y.mean(),
        linestyle="--",
        color="gray",
        label="Churn prevalence"
    )

    axes[1].set_title("Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)

    # Define output path
    output_dir = PROJECT_ROOT / config["reports"]["figures_dir"]

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save visualization
    plt.tight_layout()

    fig.savefig(
        output_dir / "model_performance_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

if __name__ == "__main__":
    config = load_config()

    # Load validation dataset
    X_val, y_val = load_processed_data(
        config, "validation"
    )

    # Define models for comparison
    model_names = [
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm"
    ]

    results = []
    probabilities = {}

    # Evaluate each trained model
    for model_name in model_names:

        model = load_model(model_name, config)

        metrics, y_pred, y_prob = evaluate_model(
            model,
            X_val,
            y_val,
            config["model"]["threshold"]
        )

        metrics["Model"] = model_name

        results.append(metrics)
        probabilities[model_name] = y_prob

    # Create model comparison table
    comparison = pd.DataFrame(results).set_index("Model")

    print("\nModel Performance Comparison:")

    print(comparison.round(4).to_string())

    # Define report directory
    reports_dir = PROJECT_ROOT / "reports"

    reports_dir.mkdir(parents=True, exist_ok=True)

    # Record classification threshold
    comparison["Threshold"] = config["model"]["threshold"]

    # Save model comparison results
    comparison.to_csv(
        reports_dir / "model_comparison.csv"
    )

    print("\nModel comparison saved successfully.")
        # Select metrics for visualization
    selected_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "Average Precision"
    ]

    # Plot performance comparison
    ax = comparison[selected_metrics].plot(
        kind="bar",
        figsize=(13, 7),
        width=0.8,
        colormap="tab10"
    )

    plt.title("Machine Learning Model Comparison", fontsize=16)
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.legend(loc="lower right")
    plt.tight_layout()

    # Save comparison chart
    output_dir = PROJECT_ROOT / config["reports"]["figures_dir"]

    plt.savefig(
        output_dir / "model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    # Generate ROC and Precision-Recall curves
    plot_model_curves(
        y_val,
        probabilities,
        config
    )