# app.py
import streamlit as st
import pandas as pd
import pickle

# Load model and preprocessing tools
with open("deposit_model.pkl", "rb") as f:
    model, scaler, label_encoders = pickle.load(f)

st.title("🏦 Bank Deposit Subscription Predictor")

st.markdown("Predict whether a client will **subscribe to a term deposit**.")

# Sidebar input form
st.sidebar.header("Client Information")

def user_input():
    age = st.sidebar.number_input("Age", 18, 100, 30)
    job = st.sidebar.selectbox("Job", label_encoders['job'].classes_)
    marital = st.sidebar.selectbox("Marital Status", label_encoders['marital'].classes_)
    education = st.sidebar.selectbox("Education", label_encoders['education'].classes_)
    default = st.sidebar.selectbox("Has Default?", label_encoders['default'].classes_)
    balance = st.sidebar.number_input("Balance (€)", -5000, 100000, 1000)
    housing = st.sidebar.selectbox("Housing Loan?", label_encoders['housing'].classes_)
    loan = st.sidebar.selectbox("Personal Loan?", label_encoders['loan'].classes_)
    contact = st.sidebar.selectbox("Contact Type", label_encoders['contact'].classes_)
    day = st.sidebar.slider("Last Contact Day", 1, 31, 15)
    month = st.sidebar.selectbox("Last Contact Month", label_encoders['month'].classes_)
    duration = st.sidebar.number_input("Contact Duration (sec)", 0, 5000, 120)
    campaign = st.sidebar.number_input("Number of Contacts", 1, 50, 1)
    pdays = st.sidebar.number_input("Days Since Last Contact", -1, 999, -1)
    previous = st.sidebar.number_input("Previous Campaign Contacts", 0, 10, 0)
    poutcome = st.sidebar.selectbox("Previous Outcome", label_encoders['poutcome'].classes_)

    data = {
        "age": age, "job": job, "marital": marital, "education": education,
        "default": default, "balance": balance, "housing": housing, "loan": loan,
        "contact": contact, "day": day, "month": month, "duration": duration,
        "campaign": campaign, "pdays": pdays, "previous": previous, "poutcome": poutcome
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input()

# Encode categorical values
for col in input_df.select_dtypes(include=['object']).columns:
    input_df[col] = label_encoders[col].transform(input_df[col])

# Scale numeric values
input_scaled = scaler.transform(input_df)

# Predict
probability = model.predict_proba(input_scaled)[0][1]
prediction = 1 if probability >= 0.5 else 0

st.subheader("Prediction Result")
st.write(f"**Deposit Probability:** {probability:.2f}")
st.write(f"**Prediction:** {'Yes (1)' if prediction == 1 else 'No (0)'}")
