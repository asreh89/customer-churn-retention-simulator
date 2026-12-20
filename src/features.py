"""Feature engineering pipeline for customer churn prediction."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import pandas as pd
import numpy as np

from src.data_prep import PROJECT_ROOT, load_config


def load_processed_data(config, split="train"):
    """Load a processed dataset and separate features and target."""

    # Validate dataset name
    if split not in ["train", "validation", "test"]:
        raise ValueError("Invalid dataset split.")

    # Define processed dataset path
    data_path = (
        PROJECT_ROOT /
        config["data"]["processed_dir"] /
        f"{split}.csv"
    )

    # Load the processed dataset
    df = pd.read_csv(data_path)

    # Get column names from configuration
    target_column = config["data"]["target_column"]
    id_column = config["data"]["id_column"]

    # Separate predictors and target
    X = df.drop(columns=[target_column, id_column])
    y = df[target_column]

    print(f"Loaded {split} dataset: {X.shape}")

    return X, y


def identify_feature_types(X):
    """Identify numerical, binary, and categorical predictors."""

    numerical_features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    binary_features = [
        "SeniorCitizen"
    ]

    categorical_features = [
        column for column in X.columns
        if column not in numerical_features + binary_features
    ]

    return numerical_features, binary_features, categorical_features

def build_preprocessor(X):
    """Build a preprocessing pipeline for customer churn features."""

    # Identify different feature types
    numerical, binary, categorical = identify_feature_types(X)

    # Create the column transformer
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                numerical
            ),
            (
                "binary",
                "passthrough",
                binary
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical
            )
        ],
        remainder="drop"
    )

    return preprocessor

if __name__ == "__main__":
    config = load_config()

    # Load training and validation datasets
    X_train, y_train = load_processed_data(config, "train")
    X_val, y_val = load_processed_data(config, "validation")

    # Build the preprocessor
    preprocessor = build_preprocessor(X_train)

    # Fit and transform training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform validation data without fitting again
    X_val_processed = preprocessor.transform(X_val)

    # Display transformed dimensions
    print("\nBefore preprocessing:", X_train.shape)
    print("After preprocessing:", X_train_processed.shape)
    print("Validation shape:", X_val_processed.shape)

    # Display generated feature names
    print("\nTransformed feature names:")
    print(preprocessor.get_feature_names_out())
        # Verify matching feature counts
    assert X_train_processed.shape[1] == X_val_processed.shape[1]

    # Verify that all transformed values are finite numbers
    assert np.isfinite(X_train_processed).all()
    assert np.isfinite(X_val_processed).all()

    # Verify that no customer records were lost
    assert X_train_processed.shape[0] == len(X_train)
    assert X_val_processed.shape[0] == len(X_val)

    print("\nFeature engineering verification passed.")