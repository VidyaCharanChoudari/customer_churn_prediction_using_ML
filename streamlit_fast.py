import os, json, joblib
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE, ".."))
ART_DIR = os.path.join(PROJECT_ROOT, "artifacts")

MODEL_PATH = os.path.join(ART_DIR, "model.joblib")
META_PATH = os.path.join(ART_DIR, "metadata.json")

st.set_page_config(page_title="Churn Predictor (Fast)", page_icon="⚡", layout="centered")
st.title("⚡ Customer Churn Prediction — Fast Inference")
st.caption("Loads a pre-trained model and serves instant predictions. No training on startup.")

if not (os.path.exists(MODEL_PATH) and os.path.exists(META_PATH)):
    st.error("Model artifacts not found. Please run the training notebook once to generate them (artifacts/model.joblib & metadata.json).")
    st.stop()

model = joblib.load(MODEL_PATH)
with open(META_PATH, "r") as f:
    meta = json.load(f)

def inputs():
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen (0/1)", [0, 1], index=0)
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12, step=1)
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly Charges (₹)", min_value=10.0, max_value=200.0, value=75.0, step=0.5)
    total = st.number_input("Total Charges (₹)", min_value=0.0, max_value=20000.0, value=900.0, step=1.0)
    return {
        "gender": gender,
        "SeniorCitizen": int(senior),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "InternetService": internet_service,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly),
        "TotalCharges": float(total),
    }

features = inputs()
if st.button("Predict Now"):
    row = pd.DataFrame([features])[meta["features_order"]]
    proba = model.predict_proba(row)[0, 1]
    pred = "Likely to Churn" if proba >= 0.5 else "Not Likely to Churn"
    st.subheader(f"Prediction: {pred}")
    st.progress(int(proba * 100))
    st.write(f"Churn Probability: {proba:.2%}")
