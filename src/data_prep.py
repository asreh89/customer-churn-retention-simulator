"""Data preparation pipeline for customer churn prediction."""
from sklearn.model_selection import train_test_split

from pathlib import Path

import pandas as pd
import yaml


# Define project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config():
    """Load project configuration from YAML file."""
    config_path = PROJECT_ROOT / "configs" / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config


def load_data(config):
    """Load raw customer churn data."""
    data_path = PROJECT_ROOT / config["data"]["raw_path"]

    df = pd.read_csv(data_path)

    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    return df

def validate_data(df, config):
    """Validate dataset structure and essential values."""

    # Define expected dataset columns
    expected_columns = [
        "customerID",
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "Churn"
    ]

    # Check whether the dataset is empty
    if df.empty:
        raise ValueError("The dataset is empty.")

    # Check for missing columns
    missing_columns = set(expected_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Check for unexpected columns
    unexpected_columns = set(df.columns) - set(expected_columns)

    if unexpected_columns:
        raise ValueError(
            f"Unexpected columns: {unexpected_columns}"
        )

    # Get column names from configuration
    id_column = config["data"]["id_column"]
    target_column = config["data"]["target_column"]

    # Check for missing customer IDs
    if df[id_column].isna().any():
        raise ValueError("Missing customer IDs found.")

    # Check for duplicate customer IDs
    if df[id_column].duplicated().any():
        raise ValueError("Duplicate customer IDs found.")

    # Validate target variable
    if not df[target_column].isin(["Yes", "No"]).all():
        raise ValueError("Invalid churn values found.")

    print("Data validation passed.")

    return True

def clean_data(df):
    """Clean customer churn data and validate numerical values."""

    # Create a copy to preserve the original dataset
    df = df.copy()

    # Identify missing or whitespace-only TotalCharges
    missing_charges = (
        df["TotalCharges"].isna() |
        df["TotalCharges"].astype("string").str.strip().eq("")
    )

    # Replace blank charges with missing values
    df.loc[missing_charges, "TotalCharges"] = pd.NA

    # Convert numerical columns to appropriate data types
    numeric_columns = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

    # Identify new customers with missing total charges
    new_customers = (
        (df["tenure"] == 0) &
        (df["TotalCharges"].isna())
    )

    # Replace missing charges for new customers
    df.loc[new_customers, "TotalCharges"] = 0.0

    # Verify that no missing values remain
    if df.isna().any().any():
        raise ValueError("Missing values remain after cleaning.")

    # Check for invalid negative numerical values
    if (df[numeric_columns] < 0).any().any():
        raise ValueError("Negative numerical values found.")

    # Validate the SeniorCitizen indicator
    if not df["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("Invalid SeniorCitizen values found.")

    # Display cleaning results
    print("Data cleaning completed.")
    print(f"Missing charges corrected: {new_customers.sum()}")
    print(f"Total missing values: {df.isna().sum().sum()}")
    print(f"Total records: {len(df)}")

    return df

def prepare_features_target(df, config):
    """Separate independent variables and target variable."""

    # Get column names from configuration
    target_column = config["data"]["target_column"]
    id_column = config["data"]["id_column"]

    # Create independent variables (X)
    X = df.drop(columns=[target_column, id_column])

    # Convert target variable to binary values (y)
    y = df[target_column].map({
        "Yes": 1,
        "No": 0
    }).astype(int)

    # Display dataset dimensions
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    # Display target distribution
    print("\nTarget distribution:")
    print(y.value_counts())

    return X, y

def split_data(X, y, config):
    """Create stratified training, validation, and test sets."""

    # Read configuration settings
    random_state = config["project"]["random_state"]
    train_size = config["split"]["train_size"]
    val_size = config["split"]["validation_size"]
    test_size = config["split"]["test_size"]

    # Validate split proportions
    if any(size <= 0 for size in [train_size, val_size, test_size]):
        raise ValueError("Split proportions must be positive.")

    if abs(train_size + val_size + test_size - 1) > 1e-8:
        raise ValueError("Split proportions must add up to 1.")

    # First split: 60% training and 40% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        train_size=train_size,
        random_state=random_state,
        stratify=y
    )

    # Calculate relative test size within temporary dataset
    relative_test_size = test_size / (val_size + test_size)

    # Second split: 20% validation and 20% testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        random_state=random_state,
        stratify=y_temp
    )

    # Store datasets in a dictionary
    datasets = {
        "train": (X_train, y_train),
        "validation": (X_val, y_val),
        "test": (X_test, y_test)
    }

    # Display dataset statistics
    print("\nDataset split summary:")

    for name, (features, target) in datasets.items():
        print(
            f"{name}: {features.shape[0]} rows, "
            f"{features.shape[1]} features, "
            f"Churn rate: {target.mean():.2%}"
        )

    return datasets

def save_datasets(datasets, df, config):
    """Save processed training, validation, and test datasets."""

    # Get output directory from configuration
    output_dir = PROJECT_ROOT / config["data"]["processed_dir"]

    # Create directory if it does not exist
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get target and customer ID column names
    target_column = config["data"]["target_column"]
    id_column = config["data"]["id_column"]

    print("\nSaving processed datasets:")

    for name, (features, target) in datasets.items():

        # Create a copy of the features
        dataset = features.copy()

        # Preserve customer IDs as metadata
        dataset.insert(
            0,
            id_column,
            df.loc[features.index, id_column]
        )

        # Add the target variable
        dataset[target_column] = target

        # Define output file path
        file_path = output_dir / f"{name}.csv"

        # Save dataset to CSV
        dataset.to_csv(file_path, index=False)

        print(f"Saved {name}.csv: {dataset.shape}")

    print("All processed datasets saved successfully.")

def verify_datasets(df, config):
    """Verify the saved datasets and detect overlapping customers."""

    # Get processed data directory
    output_dir = PROJECT_ROOT / config["data"]["processed_dir"]

    id_column = config["data"]["id_column"]
    target_column = config["data"]["target_column"]

    # Load saved datasets
    train = pd.read_csv(output_dir / "train.csv")
    validation = pd.read_csv(output_dir / "validation.csv")
    test = pd.read_csv(output_dir / "test.csv")

    # Combine all datasets
    combined = pd.concat(
        [train, validation, test],
        ignore_index=True
    )

    # Check for missing values
    if combined.isna().any().any():
        raise ValueError("Missing values in processed datasets.")

    # Check for overlapping or duplicate customers
    if combined[id_column].duplicated().any():
        raise ValueError("Overlapping customer records detected.")

    # Verify that all original customers are preserved
    if set(combined[id_column]) != set(df[id_column]):
        raise ValueError("Customer IDs do not match original data.")

    # Verify total number of records
    if len(combined) != len(df):
        raise ValueError("Record count mismatch.")

    # Validate binary target values
    if not combined[target_column].isin([0, 1]).all():
        raise ValueError("Invalid target values found.")

    print("\nDataset verification results:")
    print("No missing values.")
    print("No overlapping customers.")
    print("All customer records preserved.")
    print("Binary target values verified.")
    print("Data preparation pipeline completed successfully.")

    return True

if __name__ == "__main__":
    config = load_config()
    df = load_data(config)
    validate_data(df, config)
    df = clean_data(df)
    X, y = prepare_features_target(df, config)
    datasets = split_data(X, y, config)
    save_datasets(datasets, df, config)
    verify_datasets(df, config)
    