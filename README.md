# Customer Churn & Retention Simulator
[![Python CI](https://github.com/asreh89/customer-churn-retention-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/asreh89/customer-churn-retention-simulator/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-LightGBM-green)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Explainable AI](https://img.shields.io/badge/Explainable%20AI-SHAP-orange)


## Live Application

Explore the interactive Customer Churn & Retention Simulator:

[Launch the Live Dashboard](https://asrih-churn-retention.streamlit.app)

The application provides:

- Interactive retention campaign simulation
- Customer risk ranking and CSV exports
- Individual customer churn predictions
- What-if scenario analysis
- SHAP-based model explainability
- Machine learning performance comparisons

Financial results are simulated estimates based on model
predictions and campaign assumptions.


## Project Overview

A machine learning project designed to predict customer
churn and simulate customer retention strategies to
support data-driven business decisions.


## Dashboard Screenshots

### Campaign Overview

Interactive retention campaign simulator displaying customer risk,
estimated campaign costs, expected customer retention, net
contribution, and simulated ROI.

![Campaign Overview](docs/screenshots/campaign_overview.png)

### Customer Risk Ranking

Rank customers by predicted churn probability, filter by risk
level, and export targeted customers as CSV files.

![Customer Risk Ranking](docs/screenshots/customer_ranking.png)

### Individual Customer Prediction

Perform what-if analysis by modifying customer contracts,
payment methods, and monthly charges to compare predicted
churn probabilities.

![Customer Prediction](docs/screenshots/customer_prediction.png)

### Explainable AI — SHAP Analysis

Understand the customer-specific factors contributing to
higher or lower predicted churn risk using SHAP values.

![Explainable AI](docs/screenshots/explainable_ai.png)

### Machine Learning Model Performance

Compare classification models using accuracy, precision,
recall, F1 score, ROC-AUC, and average precision.

![Model Performance](docs/screenshots/model_performance.png)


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

## Installation and Reproducibility

### Prerequisites

- Python 3.13
- Git
- Internet connection for dependency and dataset downloads

The following instructions are designed for Windows PowerShell.

### 1. Clone the Repository

```bash
git clone https://github.com/asreh89/customer-churn-retention-simulator.git
cd customer-churn-retention-simulator
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

### 4. Download the Dataset

The project uses the IBM Telco Customer Churn sample dataset,
containing 7,043 customer records and 21 original columns.

Dataset source:
[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)

Download the dataset using PowerShell:

```powershell
New-Item -ItemType Directory -Force -Path data/raw

Invoke-WebRequest -Uri "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv" -OutFile "data/raw/telco_customer_churn.csv"
```

### 5. Prepare the Data

```powershell
python -m src.data_prep
```

This generates the stratified training, validation,
and test datasets.

### 6. Train the Machine Learning Models

```powershell
python -m src.train
```

The training pipeline generates trained model artifacts
inside the models directory.

### 7. Run Automated Tests

```powershell
python -m pytest -v
```

### 8. Launch the Streamlit Dashboard

```powershell
python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

Raw datasets and trained models are generated locally
rather than committed to the GitHub repository.

The dependency lock file was generated and tested on
Windows with Python 3.13.

## Project Architecture

```mermaid
flowchart TD
    A[IBM Telco Data] --> B[Data Cleaning]
    B --> C[Feature Prep]
    C --> D[Model Training]
    D --> E[Evaluation]
    E --> F[Model Tuning]
    F --> G[Threshold Tuning]
    G --> H[LightGBM]
    H --> I[SHAP Analysis]
    H --> J[Simulation]
    I --> K[Streamlit App]
    J --> K
    L[Pytest and CI] -.-> K

    style A fill:#475569,color:#fff
    style H fill:#16a34a,color:#fff
    style I fill:#2563eb,color:#fff
    style J fill:#2563eb,color:#fff
    style K fill:#0f766e,color:#fff
```
## Author

Mohammed Asrih
Data Science Student | Wake Technical Community College
