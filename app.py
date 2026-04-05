import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# Load model
model = joblib.load("model.pkl")
features = joblib.load("features.pkl")

st.set_page_config(page_title="Churn Predictor", page_icon="📉")
st.title("📉 Customer Churn Prediction")
st.markdown("Enter customer details to predict churn probability.")

# Input form
st.sidebar.header("Customer Details")

def user_input():
    tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.sidebar.slider("Monthly Charges ($)", 18, 120, 65)
    total_charges = tenure * monthly_charges
    contract = st.sidebar.selectbox("Contract Type", [0, 1, 2],
                  format_func=lambda x: ["Month-to-Month","One Year","Two Year"][x])
    internet_service = st.sidebar.selectbox("Internet Service", [0, 1, 2],
                  format_func=lambda x: ["DSL","Fiber Optic","No"][x])
    payment_method = st.sidebar.selectbox("Payment Method", [0, 1, 2, 3],
                  format_func=lambda x: ["Bank Transfer","Credit Card",
                                         "Electronic Check","Mailed Check"][x])
    senior_citizen = st.sidebar.selectbox("Senior Citizen", [0, 1],
                  format_func=lambda x: "Yes" if x else "No")
    tech_support = st.sidebar.selectbox("Tech Support", [0, 1, 2],
                  format_func=lambda x: ["No","Yes","No Internet"][x])

    data = {
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Contract": contract,
        "InternetService": internet_service,
        "PaymentMethod": payment_method,
        "SeniorCitizen": senior_citizen,
        "TechSupport": tech_support,
    }
    # Fill remaining features with 0
    for f in features:
        if f not in data:
            data[f] = 0
    return pd.DataFrame([data])[features]

input_df = user_input()

# Predict
prob = model.predict_proba(input_df)[0][1]
st.subheader("🔮 Churn Probability")
st.metric("Probability", f"{prob * 100:.1f}%")

if prob > 0.5:
    st.error("⚠️ High Risk — This customer is likely to churn!")
else:
    st.success("✅ Low Risk — This customer is likely to stay.")

# SHAP explanation
st.subheader("🔍 Why this prediction?")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(input_df)
fig, ax = plt.subplots()
shap.waterfall_plot(
    shap.Explanation(
        values=shap_values[0],
        base_values=explainer.expected_value,
        data=input_df.iloc[0],
        feature_names=features
    ), show=False
)
st.pyplot(fig)