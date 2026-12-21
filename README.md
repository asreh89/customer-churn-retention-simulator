# Customer Churn & Retention Simulator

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

## Author

Mohammed Asrih
Data Science Student | Wake Technical Community College
