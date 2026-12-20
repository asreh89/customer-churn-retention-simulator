"""Unit tests for the feature engineering pipeline."""

import numpy as np
import pandas as pd

from src.features import (
    identify_feature_types,
    build_preprocessor
)


def create_sample_data():
    """Create a small synthetic customer dataset."""

    return pd.DataFrame({
        "tenure": [2, 24, 60],
        "MonthlyCharges": [80.0, 60.0, 40.0],
        "TotalCharges": [160.0, 1440.0, 2400.0],
        "SeniorCitizen": [0, 1, 0],
        "Contract": ["Month-to-month", "One year", "Two year"]
    })


def test_feature_types():
    """Verify correct identification of feature types."""

    X = create_sample_data()

    numerical, binary, categorical = identify_feature_types(X)

    assert len(numerical) == 3
    assert binary == ["SeniorCitizen"]
    assert categorical == ["Contract"]


def test_preprocessing_output():
    """Verify the transformed data shape and values."""

    X = create_sample_data()

    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape == (3, 7)
    assert np.isfinite(transformed).all()


def test_unknown_categories():
    """Ensure the pipeline handles unfamiliar categories."""

    X_train = create_sample_data()
    X_new = X_train.copy()

    X_new["Contract"] = "Unknown contract"

    preprocessor = build_preprocessor(X_train)

    preprocessor.fit(X_train)
    transformed = preprocessor.transform(X_new)

    assert transformed.shape == (3, 7)
    assert np.isfinite(transformed).all()


def test_numerical_scaling():
    """Verify that scaled training features have zero mean."""

    X = create_sample_data()

    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)

    numerical_values = transformed[:, :3]

    assert np.allclose(
        numerical_values.mean(axis=0),
        0,
        atol=1e-8
    )