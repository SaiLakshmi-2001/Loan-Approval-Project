import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load model and encoders
model = pickle.load(open("loan_model.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))

st.set_page_config(page_title="Loan Approval Prediction", layout="centered")

st.title("🏦 Loan Approval Prediction App")
st.write("Enter applicant details below")

# User Inputs
city = st.selectbox("City", encoders["city"].classes_)

income = st.number_input("Income", min_value=0)
credit_score = st.number_input("Credit Score", min_value=0)
loan_amount = st.number_input("Loan Amount", min_value=0)
years_employed = st.number_input("Years Employed", min_value=0)
points = st.number_input("Points", min_value=0)

if st.button("Predict Loan Status"):

    # Encode city
    city_encoded = encoders["city"].transform([city])[0]

    # Create input array
    input_data = np.array([[city_encoded,
                            income,
                            credit_score,
                            loan_amount,
                            years_employed,
                            points]])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Not Approved")