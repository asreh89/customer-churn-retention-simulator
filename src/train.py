"""Machine learning model training for customer churn prediction."""

import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.data_prep import PROJECT_ROOT, load_config
from src.features import load_processed_data, build_preprocessor


def train_logistic_regression(X_train, y_train, config):
    """Train a logistic regression classification pipeline."""

    # Build feature engineering pipeline
    preprocessor = build_preprocessor(X_train)

    # Initialize logistic regression model
    classifier = LogisticRegression(
        max_iter=1000,
        random_state=config["project"]["random_state"]
    )

    # Combine preprocessing and classification
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # Train the complete pipeline
    print("\nTraining Logistic Regression...")

    model.fit(X_train, y_train)

    print("Logistic Regression training completed.")

    return model


def save_model(model, model_name, config):
    """Save a trained machine learning pipeline."""

    output_dir = PROJECT_ROOT / config["model"]["output_dir"]

    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / f"{model_name}.joblib"

    joblib.dump(model, model_path)

    print(f"Model saved: {model_path}")

    return model_path

def train_random_forest(X_train, y_train, config):
    """Train a Random Forest classification pipeline."""

    # Build preprocessing pipeline
    preprocessor = build_preprocessor(X_train)

    # Initialize Random Forest classifier
    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        random_state=config["project"]["random_state"],
        n_jobs=-1
    )

    # Combine preprocessing and classification
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # Train the complete pipeline
    print("\nTraining Random Forest...")

    model.fit(X_train, y_train)

    print("Random Forest training completed.")

    return model
def train_xgboost(X_train, y_train, config):
    """Train an XGBoost classification pipeline."""

    # Build preprocessing pipeline
    preprocessor = build_preprocessor(X_train)

    # Initialize XGBoost classifier
    classifier = XGBClassifier(
        objective="binary:logistic",
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=config["project"]["random_state"],
        n_jobs=-1
    )

    # Combine preprocessing and classification
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # Train the complete pipeline
    print("\nTraining XGBoost...")

    model.fit(X_train, y_train)

    print("XGBoost training completed.")

    return model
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
if __name__ == "__main__":
    config = load_config()

    # Load training dataset
    X_train, y_train = load_processed_data(config, "train")

    # Train and save Logistic Regression
    logistic_model = train_logistic_regression(
        X_train, y_train, config
    )

    save_model(
        logistic_model, "logistic_regression", config
    )

    # Train and save Random Forest
    forest_model = train_random_forest(
        X_train, y_train, config
    )

    save_model(
        forest_model, "random_forest", config
    )
    # Train and save XGBoost
    xgb_model = train_xgboost(
        X_train, y_train, config
    )

    save_model(
        xgb_model, "xgboost", config
    )
    # Train and save LightGBM
    lgbm_model = train_lightgbm(
        X_train, y_train, config
    )

    save_model(
        lgbm_model, "lightgbm", config
    )