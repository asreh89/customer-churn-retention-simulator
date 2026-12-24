"""Interactive customer churn and retention dashboard."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import shap

from src.bootstrap import ensure_demo_assets
from src.data_prep import load_config
from src.features import load_processed_data
from src.evaluate import load_model
from src.simulator import simulate_campaign

from sklearn.metrics import confusion_matrix

from src.data_prep import PROJECT_ROOT
from src.evaluate import evaluate_model

# Configure the dashboard
st.set_page_config(
    page_title="Customer Churn & Retention Simulator",
    page_icon="📊",
    layout="wide"
)


@st.cache_resource
def load_prediction_model():
    config = load_config()
    model_name = config["final_model"]["name"]

    model = load_model(model_name, config)

    # Limit LightGBM CPU usage for cloud deployment
    if model_name == "lightgbm":
        model.named_steps["classifier"].set_params(n_jobs=1)

    return model

@st.cache_data
def load_customer_data():
    """Load the validation demonstration dataset."""

    config = load_config()

    X, _ = load_processed_data(
        config,
        "validation"
    )

    return X
# ==========================================
# Automatic deployment initialization
# ==========================================

@st.cache_resource
def initialize_application():
    """Prepare required application resources."""

    ensure_demo_assets()

    return True


with st.spinner("Preparing application resources..."):

    initialize_application()

# Load project resources
config = load_config()

model = load_prediction_model()

customers = load_customer_data()


# Dashboard header
st.title("Customer Churn & Retention Simulator")

st.markdown(
    "Machine learning-powered customer retention "
    "and business decision support."
)

st.divider()


# Display project information
col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Customers",
    f"{len(customers):,}"
)

col2.metric(
    "Selected Model",
    "LightGBM"
)

col3.metric(
    "Default Risk Threshold",
    config["final_model"]["threshold"]
)

st.success("Machine learning model loaded successfully.")
# ==========================================
# Interactive campaign settings
# ==========================================

st.sidebar.header("Campaign Settings")

threshold = st.sidebar.slider(
    "Churn Risk Threshold",
    min_value=0.05,
    max_value=0.95,
    value=float(config["final_model"]["threshold"]),
    step=0.01
)

campaign_cost = st.sidebar.slider(
    "Campaign Cost per Customer ($)",
    min_value=5.0,
    max_value=100.0,
    value=float(config["business"]["campaign_cost"]),
    step=5.0
)

retention_rate = st.sidebar.slider(
    "Retention Success Rate (%)",
    min_value=0,
    max_value=100,
    value=int(
        config["business"]["retention_success_rate"] * 100
    ),
    step=5
)

customer_value = st.sidebar.slider(
    "Retained Customer Value ($)",
    min_value=100.0,
    max_value=1000.0,
    value=float(config["business"]["retained_customer_value"]),
    step=50.0
)

st.sidebar.caption(
    "Adjust campaign assumptions to explore "
    "different customer retention scenarios."
)
# ==========================================
# Customer churn prediction
# ==========================================
@st.cache_data(max_entries=4)
def get_churn_probabilities(customer_data):
    trained_model = load_prediction_model()
    return trained_model.predict_proba(customer_data)[:, 1]


probabilities = get_churn_probabilities(customers)



# ==========================================
# Run retention simulation
# ==========================================

results = simulate_campaign(
    probabilities=probabilities,
    threshold=threshold,
    campaign_cost=campaign_cost,
    retention_success_rate=retention_rate / 100,
    retained_customer_value=customer_value
)

# ==========================================
# Dashboard navigation
# ==========================================

tab_overview, tab_customers, tab_prediction, tab_shap, tab_models = st.tabs([
    "Campaign Overview",
    "Customer Ranking",
    "Customer Prediction",
    "Explainable AI",
    "Model Performance"
])

with tab_overview:
    # ==========================================
    # Campaign performance dashboard
    # ==========================================

    st.divider()

    st.header("Campaign Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Targeted Customers",
        f"{results['Targeted Customers']:,}"
    )

    col2.metric(
        "Expected Churners Targeted",
        f"{results['Expected Churners Targeted']:,.2f}"
    )

    col3.metric(
        "Expected Customers Retained",
        f"{results['Expected Customers Retained']:,.2f}"
    )


    # ==========================================
    # Financial performance dashboard
    # ==========================================

    st.header("Financial Impact")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Campaign Cost",
        f"${results['Campaign Cost']:,.2f}"
    )

    col2.metric(
        "Contribution Preserved",
        f"${results['Contribution Preserved']:,.2f}"
    )

    col3.metric(
        "Net Contribution",
        f"${results['Net Contribution']:,.2f}"
    )

    roi = results["ROI (%)"]

    col4.metric(
        "Simulated ROI",
        f"{roi:,.2f}%" if roi is not None else "N/A"
    )


    # ==========================================
    # Business recommendation
    # ==========================================

    if results["Targeted Customers"] == 0:
        st.info("No customers meet the selected risk threshold.")

    elif results["Net Contribution"] > 0:
        st.success(
            "The campaign is projected to generate "
            "a positive net contribution."
        )

    elif results["Net Contribution"] < 0:
        st.warning(
            "The campaign is projected to generate a loss. "
            "Consider adjusting your campaign assumptions."
        )

    else:
        st.info("The campaign is projected to break even.")

    st.caption(
        "Financial projections are simulated estimates based "
        "on model probabilities and assumed campaign effectiveness. "
        "They do not represent guaranteed financial outcomes."
    )

    # ==========================================
    # Customer risk analysis
    # ==========================================

    st.divider()

    st.header("Customer Risk Analysis")

    risk_data = pd.DataFrame({
        "Churn Probability": probabilities
    })

    risk_data["Risk Level"] = pd.cut(
        risk_data["Churn Probability"],
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=[
            "Low Risk",
            "Moderate Risk",
            "High Risk",
            "Critical Risk"
        ],
        include_lowest=True
    )

    risk_data["Targeted"] = np.where(
        risk_data["Churn Probability"] >= threshold,
        "Yes",
        "No"
    )

    risk_summary = (
        risk_data["Risk Level"]
        .value_counts(sort=False)
        .reset_index()
    )

    risk_summary.columns = [
        "Risk Level",
        "Customers"
    ]
    # ==========================================
    # Risk analysis visualizations
    # ==========================================

    risk_colors = {
        "Low Risk": "#16A34A",
        "Moderate Risk": "#EAB308",
        "High Risk": "#F97316",
        "Critical Risk": "#DC2626"
    }

    col1, col2 = st.columns(2)

    with col1:

        fig_risk = px.pie(
            risk_summary,
            names="Risk Level",
            values="Customers",
            title="Customer Risk Segmentation",
            hole=0.4,
            color="Risk Level",
            color_discrete_map=risk_colors
        )

        fig_risk.update_traces(
            textinfo="percent+label"
        )

        st.plotly_chart(fig_risk)


    with col2:

        fig_probability = px.histogram(
            risk_data,
            x="Churn Probability",
            nbins=30,
            title="Churn Probability Distribution",
            color_discrete_sequence=["#2563EB"]
        )

        fig_probability.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Threshold: {threshold:.2f}"
        )

        fig_probability.update_layout(
            xaxis_title="Predicted Churn Probability",
            yaxis_title="Number of Customers",
            bargap=0.05
        )

        st.plotly_chart(fig_probability)
    # ==========================================
    # Financial performance visualization
    # ==========================================

    st.header("Campaign Financial Performance")

    financial_data = pd.DataFrame({

        "Metric": [
            "Campaign Cost",
            "Contribution Preserved",
            "Net Contribution"
        ],

        "Amount": [
            results["Campaign Cost"],
            results["Contribution Preserved"],
            results["Net Contribution"]
        ]
    })

    fig_financial = px.bar(
        financial_data,
        x="Metric",
        y="Amount",
        color="Metric",
        text_auto=",.2f",
        color_discrete_map={
            "Campaign Cost": "#DC2626",
            "Contribution Preserved": "#2563EB",
            "Net Contribution": "#16A34A"
        },
        title="Estimated Campaign Financial Impact"
    )

    fig_financial.update_layout(
        showlegend=False,
        xaxis_title=None,
        yaxis_title="Amount ($)"
    )

    fig_financial.update_traces(
        textposition="outside"
    )

    st.plotly_chart(fig_financial)


with tab_customers:
    # ==========================================
    # Customer risk ranking
    # ==========================================

    st.divider()

    st.header("Customer Risk Ranking")

    # Combine customer information with model predictions
    customer_ranking = customers[
        ["tenure", "Contract", "InternetService", "MonthlyCharges"]
    ].copy().reset_index(drop=True)

    # Generate anonymous demonstration customer IDs
    customer_ranking.insert(
        0,
        "Customer ID",
        [
            f"CUST-{i:05d}"
            for i in range(1, len(customers) + 1)
        ]
    )

    customer_ranking["Churn Probability"] = probabilities

    customer_ranking["Risk Level"] = risk_data["Risk Level"]

    customer_ranking["Targeted"] = risk_data["Targeted"]

    # Estimated contribution from contacting each customer
    customer_ranking["Expected Net Contribution"] = (
        customer_ranking["Churn Probability"]
        * (retention_rate / 100)
        * customer_value
        - campaign_cost
    )

    # Rank customers by predicted churn probability
    customer_ranking = customer_ranking.sort_values(
        by="Churn Probability",
        ascending=False
    )

    customer_ranking = customer_ranking.reset_index(drop=True)
    # ==========================================
    # Customer table filters
    # ==========================================

    col1, col2, col3 = st.columns(3)

    with col1:

        selected_risk = st.multiselect(
            "Filter by Risk Level",
            options=[
                "Low Risk",
                "Moderate Risk",
                "High Risk",
                "Critical Risk"
            ],
            default=[
                "High Risk",
                "Critical Risk"
            ]
        )

    with col2:

        targeted_only = st.checkbox(
            "Show Targeted Customers Only",
            value=True
        )

    with col3:

        display_count = st.selectbox(
            "Number of Customers to Display",
            options=[10, 25, 50, 100, 250, 500, 1500],
            index=2
        )

    filtered_customers = customer_ranking[
        customer_ranking["Risk Level"].isin(selected_risk)
    ].copy()

    if targeted_only:

        filtered_customers = filtered_customers[
            filtered_customers["Targeted"] == "Yes"
        ]

    st.write(
        f"Showing {min(display_count, len(filtered_customers)):,} "
        f"of {len(filtered_customers):,} matching customers."
    )
    # ==========================================
    # Display customer risk table
    # ==========================================

    display_table = filtered_customers.head(
        display_count
    ).copy()

    # Convert probability to a percentage
    display_table["Churn Probability"] *= 100

    st.dataframe(
        display_table,
        hide_index=True,
        column_config={

            "Churn Probability":
                st.column_config.ProgressColumn(
                    "Churn Probability",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%"
                ),

            "MonthlyCharges":
                st.column_config.NumberColumn(
                    "Monthly Charges",
                    format="$%.2f"
                ),

            "Expected Net Contribution":
                st.column_config.NumberColumn(
                    "Expected Net Contribution",
                    format="$%.2f"
                ),

            "tenure":
                st.column_config.NumberColumn(
                    "Tenure (Months)"
                )
        }
    )
    # ==========================================
    # Export customer campaign lists
    # ==========================================

    targeted_customers = customer_ranking[
        customer_ranking["Targeted"] == "Yes"
    ].copy()

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            label="Download Filtered Customers (CSV)",
            data=filtered_customers.to_csv(index=False),
            file_name="filtered_customers.csv",
            mime="text/csv"
        )

    with col2:

        st.download_button(
            label="Download All Targeted Customers (CSV)",
            data=targeted_customers.to_csv(index=False),
            file_name="retention_campaign_targets.csv",
            mime="text/csv"
        )

    st.caption(
        "Anonymous demonstration IDs are used. "
        "Churn probabilities and financial estimates "
        "are model-based projections."
    )


with tab_prediction:
    # ==========================================
    # Individual customer churn prediction
    # ==========================================

    st.divider()

    st.header("Individual Customer Churn Prediction")

    st.markdown(
        "Select a customer and explore how different "
        "customer characteristics affect predicted churn risk."
    )

    # Select a customer from the ranked list
    selected_customer = st.selectbox(
        "Select Customer",
        options=customer_ranking["Customer ID"].tolist()
    )

    # Retrieve the original customer row
    customer_position = int(
        selected_customer.split("-")[1]
    ) - 1

    original_customer = customers.iloc[
        [customer_position]
    ].copy()

    # Calculate the original churn probability
    original_probability = float(
        model.predict_proba(original_customer)[0, 1]
    )
    # ==========================================
    # Customer scenario settings
    # ==========================================

    st.subheader("Customer Profile")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Tenure",
        f"{int(original_customer['tenure'].iloc[0])} months"
    )

    col2.metric(
        "Internet Service",
        original_customer["InternetService"].iloc[0]
    )

    col3.metric(
        "Original Churn Risk",
        f"{original_probability:.2%}"
    )

    st.subheader("Modify Customer Scenario")

    contract_options = [
        "Month-to-month",
        "One year",
        "Two year"
    ]

    payment_options = [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    col1, col2, col3 = st.columns(3)

    with col1:

        new_contract = st.selectbox(
            "Contract Type",
            options=contract_options,
            index=contract_options.index(
                original_customer["Contract"].iloc[0]
            ),
            key=f"contract_{selected_customer}"
        )

    with col2:

        new_payment = st.selectbox(
            "Payment Method",
            options=payment_options,
            index=payment_options.index(
                original_customer["PaymentMethod"].iloc[0]
            ),
            key=f"payment_{selected_customer}"
        )

    with col3:

        new_monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=150.0,
            value=float(
                original_customer["MonthlyCharges"].iloc[0]
            ),
            step=1.0,
            key=f"charges_{selected_customer}"
        )
    # ==========================================
    # Predict hypothetical customer scenario
    # ==========================================

    modified_customer = original_customer.copy()

    modified_customer["Contract"] = new_contract

    modified_customer["PaymentMethod"] = new_payment

    modified_customer["MonthlyCharges"] = new_monthly_charges

    # Generate a new prediction
    modified_probability = float(
        model.predict_proba(modified_customer)[0, 1]
    )

    risk_change = (
        modified_probability - original_probability
    ) * 100


    # ==========================================
    # Display prediction comparison
    # ==========================================

    st.subheader("Churn Risk Prediction")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original Churn Risk",
        f"{original_probability:.2%}"
    )

    col2.metric(
        "Scenario Churn Risk",
        f"{modified_probability:.2%}",
        delta=f"{risk_change:+.2f} pp",
        delta_color="inverse"
    )

    col3.metric(
        "Campaign Decision",
        "Target Customer"
        if modified_probability >= threshold
        else "Do Not Target"
    )
    # ==========================================
    # Customer scenario visualization
    # ==========================================

    scenario_data = pd.DataFrame({

        "Scenario": [
            "Original Customer",
            "Modified Customer"
        ],

        "Churn Probability": [
            original_probability * 100,
            modified_probability * 100
        ]
    })

    fig_scenario = px.bar(
        scenario_data,
        x="Scenario",
        y="Churn Probability",
        color="Scenario",
        text_auto=".2f",
        color_discrete_sequence=[
            "#DC2626",
            "#2563EB"
        ],
        title="Customer Churn Risk Comparison"
    )

    fig_scenario.update_layout(
        showlegend=False,
        xaxis_title=None,
        yaxis_title="Churn Probability (%)",
        yaxis_range=[0, 110]
    )

    fig_scenario.add_hline(
        y=threshold * 100,
        line_dash="dash",
        line_color="orange",
        annotation_text="Campaign Threshold"
    )

    st.plotly_chart(fig_scenario)

    st.info(
        "Scenario predictions describe model associations. "
        "They do not establish that changing a customer's "
        "contract, payment method, or charges will cause "
        "a reduction in churn."
    )


with tab_shap:
    # ==========================================
    # Explainable AI - SHAP
    # ==========================================

    st.divider()

    st.header("Explainable AI — Customer Churn Drivers")

    st.markdown(
        "Understand which customer characteristics "
        "increase or decrease the model's predicted churn risk."
    )


    @st.cache_resource
    def load_shap_explainer():
        """Create and cache the SHAP explainer."""

        config = load_config()

        trained_model = load_prediction_model()

        X_train, _ = load_processed_data(
            config,
            "train"
        )

        preprocessor = trained_model.named_steps[
            "preprocessor"
        ]

        classifier = trained_model.named_steps[
            "classifier"
        ]

        # Use training data as the explanation background
        background = X_train.sample(
            n=min(100, len(X_train)),
            random_state=42
        )

        background_transformed = preprocessor.transform(
            background
        )

        explainer = shap.TreeExplainer(
            classifier,
            data=background_transformed,
            model_output="raw"
        )

        return explainer
    # ==========================================
    # Select customer explanation scenario
    # ==========================================

    explanation_type = st.radio(
        "Select Prediction to Explain",
        options=[
            "Original Customer",
            "Modified Customer"
        ],
        horizontal=True
    )

    if explanation_type == "Original Customer":
        customer_to_explain = original_customer
    else:
        customer_to_explain = modified_customer

    @st.cache_data(max_entries=128)
    def get_customer_shap_values(customer):
        fitted_model = load_prediction_model()
        preprocessor = fitted_model.named_steps["preprocessor"]

        transformed_customer = preprocessor.transform(customer)

        explainer = load_shap_explainer()
        explanation = explainer(transformed_customer)

        return (
            explanation.values[0],
            preprocessor.get_feature_names_out()
        )

    shap_values, feature_names = get_customer_shap_values(
        customer_to_explain
    )


    # ==========================================
    # Prepare SHAP visualization data
    # ==========================================

    shap_data = pd.DataFrame({

        "Feature": feature_names,

        "SHAP Value": shap_values

    })

    # Simplify feature names for the dashboard
    shap_data["Feature"] = (
        shap_data["Feature"]
        .str.replace(r"^(numerical|categorical|binary)__", "", regex=True)
        .str.replace("_", " ", regex=False)
    )

    shap_data["Absolute Impact"] = (
        shap_data["SHAP Value"].abs()
    )

    shap_data["Impact"] = np.where(
        shap_data["SHAP Value"] >= 0,
        "Increases Churn Risk",
        "Decreases Churn Risk"
    )

    top_shap = (
        shap_data
        .nlargest(10, "Absolute Impact")
        .sort_values("Absolute Impact")
    )
    # ==========================================
    # Individual SHAP feature impact chart
    # ==========================================

    fig_shap = px.bar(
        top_shap,
        x="SHAP Value",
        y="Feature",
        orientation="h",
        color="Impact",
        title=f"Top Churn Drivers — {selected_customer}",
        color_discrete_map={
            "Increases Churn Risk": "#DC2626",
            "Decreases Churn Risk": "#2563EB"
        },
        text_auto=".3f"
    )

    fig_shap.add_vline(
        x=0,
        line_color="gray"
    )

    fig_shap.update_layout(
        xaxis_title="SHAP Value (Log-Odds Impact)",
        yaxis_title=None,
        height=500,
        legend_title=None,
        yaxis={"categoryorder": "array",
               "categoryarray": top_shap["Feature"].tolist()}
    )

    st.plotly_chart(fig_shap)

    st.caption(
        "Positive SHAP values increase the predicted churn "
        "score, while negative values decrease it. "
        "SHAP values are expressed in log-odds, "
        "not percentage-point changes in probability."
    )
    # ==========================================
    # Summarize individual churn drivers
    # ==========================================

    st.subheader("Key Prediction Drivers")

    positive_drivers = (
        shap_data[shap_data["SHAP Value"] > 0]
        .nlargest(3, "SHAP Value")
    )

    negative_drivers = (
        shap_data[shap_data["SHAP Value"] < 0]
        .nsmallest(3, "SHAP Value")
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Factors Increasing Churn Risk**")

        if positive_drivers.empty:
            st.write("No positive contributions identified.")

        for _, row in positive_drivers.iterrows():

            st.write(
                f"- {row['Feature']}: "
                f"+{row['SHAP Value']:.3f}"
            )

    with col2:

        st.markdown("**Factors Decreasing Churn Risk**")

        if negative_drivers.empty:
            st.write("No negative contributions identified.")

        for _, row in negative_drivers.iterrows():

            st.write(
                f"- {row['Feature']}: "
                f"{row['SHAP Value']:.3f}"
            )

    st.info(
        "SHAP explains model predictions, not causal "
        "relationships. Demographic features should be "
        "reviewed for fairness before using predictions "
        "in real-world retention decisions."
    )


with tab_models:
    # ==========================================
    # Machine learning model performance
    # ==========================================

    st.divider()

    st.header("Machine Learning Model Performance")

    st.markdown(
        "Compare machine learning algorithms evaluated "
        "on the validation dataset."
    )

    comparison_path = (
        PROJECT_ROOT
        / "reports"
        / "tuned_model_comparison.csv"
    )

    if comparison_path.exists():

        comparison = pd.read_csv(comparison_path)

        st.dataframe(
            comparison.round(4),
            hide_index=True
        )

        fig_comparison = px.bar(
            comparison,
            x="Model",
            y=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC-AUC",
                "Average Precision"
            ],
            barmode="group",
            title="Machine Learning Model Comparison",
            labels={
                "value": "Performance Score",
                "variable": "Evaluation Metric"
            }
        )

        fig_comparison.update_layout(
            yaxis_range=[0, 1],
            xaxis_title="Machine Learning Model",
            xaxis_tickangle=-20,
            legend_title=None,
            height=500
        )

        st.plotly_chart(fig_comparison)

    else:

        st.warning(
            "Model comparison report was not found."
        )
    # ==========================================
    # Final held-out test performance
    # ==========================================

    st.subheader("Final Test Performance — LightGBM")


    @st.cache_data
    def load_final_test_performance():
        """Evaluate the locked model on the held-out test set."""

        config = load_config()

        final_model = load_prediction_model()

        X_test, y_test = load_processed_data(
            config,
            "test"
        )

        final_threshold = config["final_model"]["threshold"]

        metrics, y_pred, y_prob = evaluate_model(
            final_model,
            X_test,
            y_test,
            final_threshold
        )

        matrix = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        )

        return metrics, matrix


    test_metrics, test_matrix = load_final_test_performance()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Test Accuracy",
        f"{test_metrics['Accuracy']:.2%}"
    )

    col2.metric(
        "Test Precision",
        f"{test_metrics['Precision']:.2%}"
    )

    col3.metric(
        "Test Recall",
        f"{test_metrics['Recall']:.2%}"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Test F1 Score",
        f"{test_metrics['F1 Score']:.4f}"
    )

    col5.metric(
        "Test ROC-AUC",
        f"{test_metrics['ROC-AUC']:.4f}"
    )

    col6.metric(
        "Test Average Precision",
        f"{test_metrics['Average Precision']:.4f}"
    )

    st.caption(
        "Final evaluation uses the held-out test dataset "
        "and the locked validation-selected threshold of "
        f"{config['final_model']['threshold']:.2f}."
    )
    # ==========================================
    # Final test confusion matrix
    # ==========================================

    fig_confusion = px.imshow(
        test_matrix,
        x=["No Churn", "Churn"],
        y=["No Churn", "Churn"],
        text_auto=True,
        color_continuous_scale="Blues",
        title="LightGBM — Final Test Confusion Matrix",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Customers"
        },
        aspect="auto"
    )

    fig_confusion.update_layout(
        height=450
    )

    st.plotly_chart(fig_confusion)

    tn, fp, fn, tp = test_matrix.ravel()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("True Negatives", f"{tn:,}")

    col2.metric("False Positives", f"{fp:,}")

    col3.metric("False Negatives", f"{fn:,}")

    col4.metric("True Positives", f"{tp:,}")
    # ==========================================
    # Model selection justification
    # ==========================================

    st.subheader("Why LightGBM Was Selected")

    st.success(
        "LightGBM with a classification threshold of 0.37 "
        "was selected because it generated the highest "
        "simulated net contribution on the validation dataset "
        "among the evaluated models and thresholds."
    )

    st.markdown("""
- Logistic Regression achieved the highest validation
  accuracy and ROC-AUC.
- XGBoost achieved the highest validation average precision.
- LightGBM achieved the highest optimized validation
  F1 score and simulated business contribution.
- Final test evaluation was conducted using the locked
  model and threshold.
""")

    st.info(
        "Model selection was based on business objectives "
        "rather than prediction accuracy alone. "
        "Financial results depend on campaign assumptions."
    )

st.caption(
    "Demonstration dataset: validation split. "
    "Developed by Mohammed Asrih | Data Science Portfolio"
)
