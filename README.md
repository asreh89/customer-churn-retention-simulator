# Customer Churn & Retention Simulator
[![Python CI](https://github.com/asreh89/customer-churn-retention-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/asreh89/customer-churn-retention-simulator/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-LightGBM-green)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Explainable AI](https://img.shields.io/badge/Explainable%20AI-SHAP-orange)

## Project Overview

A machine learning project designed to predict customer
churn and simulate customer retention strategies to
support data-driven business decisions.

## Objectives

- Analyze customer behavior and identify churn drivers.
- Build and compare machine learning models.
- Optimize classification thresholds.
- Explain model predictions using SHAP.
- Simulate retention strategies and their financial impact.
- Develop an interactive Streamlit dashboard.

## Technologies

- Python 3.13
- Pandas and NumPy
- Scikit-learn
- XGBoost and LightGBM
- SHAP
- Matplotlib, Seaborn and Plotly
- Streamlit
- Pytest
- Git and GitHub

## Project Status

In development.

## Exploratory Data Analysis

The analysis identified customer tenure, contract
type, payment method, monthly charges, and internet
service as promising predictors of customer churn.

### Customer Churn Distribution

![Churn Distribution](reports/figures/churn_distribution.png)

### Churn by Contract Type

![Contract Analysis](reports/figures/churn_by_contract.png)

### Correlation Analysis

![Correlation Heatmap](reports/figures/correlation_heatmap.png)

## Data Preparation Pipeline

The project includes an automated data preparation
pipeline that performs:

- Configuration loading using YAML.
- Dataset schema validation.
- Missing value treatment and data type conversion.
- Feature and target separation.
- Stratified training, validation, and test splitting.
- Processed dataset generation.
- Customer overlap and record count verification.

### Run the Pipeline

Run the following command from the project root:

```bash
python -m src.data_prep
```

The pipeline generates three processed datasets:

- `train.csv`
- `validation.csv`
- `test.csv`

## Initial Model Comparison

Four classification algorithms were trained and
evaluated using the validation dataset.

| Model | Accuracy | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.8240 | 0.5936 | 0.6416 | 0.8600 |
| Random Forest | 0.8062 | 0.4947 | 0.5754 | 0.8563 |
| XGBoost | 0.8148 | 0.5294 | 0.6027 | 0.8571 |
| LightGBM | 0.8105 | 0.5348 | 0.5997 | 0.8561 |

![Model Comparison](reports/figures/model_comparison.png)

Logistic Regression currently provides the strongest
overall validation performance at the default
classification threshold of 0.50.

Further hyperparameter and threshold optimization
will be conducted before selecting the final model.

## Final Model and Business Results

**Selected Model:** LightGBM

**Classification Threshold:** 0.37

**Selection Criterion:** Maximum simulated net contribution
on the validation dataset.

### Held-Out Test Performance

| Metric | Result |
|---|---:|
| Test Customers | 1,409 |
| Accuracy | 77.00% |
| Precision | 55.68% |
| Recall | 65.51% |
| F1 Score | 0.6020 |

### Retention Campaign Simulation

| Metric | Result |
|---|---:|
| Targeted Customers | 440 |
| Expected Customers Retained | 61.25 |
| Campaign Cost | $13,200 |
| Expected Contribution Preserved | $24,500 |
| Expected Net Contribution | $11,300 |
| Simulated ROI | 85.61% |

Financial results are simulated using an assumed campaign cost
of $30 per targeted customer, a 25% retention success rate,
and $400 in preserved contribution per retained customer.
They do not represent actual realized financial returns.

### Automated Testing

The project includes nine unit tests covering feature
engineering, categorical encoding, numerical scaling,
campaign calculations, threshold boundaries, and input
validation.

GitHub Actions automatically validates Python syntax,
installs dependencies, and executes the unit tests.

## Author

Mohammed Asrih
Data Science Student | Wake Technical Community College
