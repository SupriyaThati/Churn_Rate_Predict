import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("churn_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Customer Churn Prediction")

st.markdown("### Enter Customer Details to Predict Churn")

# Feature Inputs
age = st.number_input("Customer Age", min_value=10, max_value=100, value=30)
gender = st.selectbox("Gender", ["Male", "Female"])
product_category = st.selectbox("Product Category", ["Electronics", "Clothing", "Groceries", "Home", "Beauty"])
product_price = st.number_input("Product Price ($)", min_value=1.0, value=100.0)
quantity = st.number_input("Quantity Purchased", min_value=1, value=1)
total_purchase = st.number_input("Total Purchase Amount ($)", min_value=1.0, value=100.0)
payment_method = st.selectbox("Payment Method", ["Credit Card", "Debit Card", "UPI", "Cash", "PayPal"])
returns = st.selectbox("Returns", ["Yes", "No"])

# Prepare input DataFrame
input_data = pd.DataFrame([{
    "Customer Age": age,
    "Gender": gender,
    "Product Category": product_category,
    "Product Price": product_price,
    "Quantity": quantity,
    "Total Purchase Amount": total_purchase,
    "Payment Method": payment_method,
    "Returns": returns
}])

# Predict
if st.button("Predict Churn"):
    prediction = model.predict(input_data)[0]
    churn_label = "Yes" if prediction == 1 else "No"
    st.success(f"### Predicted Churn: **{churn_label}**")

with open("churn_model.pkl", "rb") as f:
    st.download_button(
        label="Download Trained Model",
        data=f,
        file_name="churn_model.pkl",
        mime="application/octet-stream"
    )
