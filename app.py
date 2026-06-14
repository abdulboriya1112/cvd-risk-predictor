"""
Cardiovascular Disease Risk Predictor - simple web app
------------------------------------------------------
A small Streamlit app that wraps the project's best model (XGBoost) in a web page.
A user enters patient details and gets a predicted risk of cardiovascular disease.

This is the "frontend" for the project. You do NOT need to be a web developer to run it:
just follow DEPLOY_GUIDE.txt to put it online for free and get a real website link.

Run locally:   streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBClassifier

st.set_page_config(page_title="CVD Risk Predictor", page_icon="❤️", layout="centered")


# ----------------------------------------------------------------------
# 1. Load data (real Kaggle file if present, otherwise a demo sample)
# ----------------------------------------------------------------------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("cardio_train.csv", sep=";")
        source = "real Kaggle dataset"
    except FileNotFoundError:
        rng = np.random.default_rng(42)
        n = 20000
        age_years = rng.normal(53.2, 7.3, n).clip(30, 75)
        height = rng.normal(164.4, 8.2, n).clip(140, 200)
        weight = rng.normal(74.2, 14.4, n).clip(40, 150)
        ap_hi = rng.normal(128.8, 16.3, n).clip(90, 200)
        ap_lo = rng.normal(81.7, 11.2, n).clip(60, 120)
        chol = rng.choice([1, 2, 3], n, p=[0.524, 0.30, 0.176])
        bmi = weight / (height / 100) ** 2
        z = lambda x: (x - x.mean()) / x.std()
        risk = (0.9 * z(age_years) + 0.8 * z(ap_hi) + 0.5 * z(bmi)
                + 0.4 * (chol - 1) + rng.normal(0, 1.1, n))
        df = pd.DataFrame({
            "age": (age_years * 365).astype(int), "gender": rng.choice([1, 2], n),
            "height": height, "weight": weight, "ap_hi": ap_hi, "ap_lo": ap_lo,
            "cholesterol": chol, "gluc": rng.choice([1, 2, 3], n),
            "smoke": rng.choice([0, 1], n), "alco": rng.choice([0, 1], n),
            "active": rng.choice([0, 1], n),
            "cardio": (risk > np.median(risk)).astype(int),
        })
        source = "demo sample (real cardio_train.csv not found)"
    return df, source


@st.cache_resource
def train_model():
    df, source = load_data()
    if "id" in df.columns:
        df = df.drop(columns="id")
    df["bmi"] = df["weight"] / (df["height"] / 100) ** 2
    df["age_years"] = (df["age"] / 365).round(1)
    df = df.drop(columns="age")
    y = df["cardio"]
    X = df.drop(columns="cardio")
    model = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                          eval_metric="logloss", verbosity=0, random_state=42)
    model.fit(X, y)
    return model, X.columns.tolist(), source


model, feature_order, data_source = train_model()


# ----------------------------------------------------------------------
# 2. Page layout
# ----------------------------------------------------------------------
st.title("❤️ Cardiovascular Disease Risk Predictor")
st.write(
    "Enter the patient details below and the model (XGBoost) will estimate the "
    "risk of cardiovascular disease. Built for the BTEC project "
    "*Study of Machine Learning Models for Prediction Accuracy*."
)
st.caption(f"Model trained on: {data_source}")

st.subheader("Patient details")
col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age (years)", 30, 80, 53)
    gender = st.selectbox("Gender", ["Female", "Male"])
    height = st.slider("Height (cm)", 140, 210, 165)
    weight = st.slider("Weight (kg)", 40, 180, 74)
    ap_hi = st.slider("Systolic BP (ap_hi)", 90, 200, 129)
with col2:
    ap_lo = st.slider("Diastolic BP (ap_lo)", 50, 130, 82)
    cholesterol = st.selectbox("Cholesterol", [1, 2, 3],
                               format_func=lambda x: {1: "Normal", 2: "Above normal", 3: "Well above"}[x])
    gluc = st.selectbox("Glucose", [1, 2, 3],
                        format_func=lambda x: {1: "Normal", 2: "Above normal", 3: "Well above"}[x])
    smoke = 1 if st.checkbox("Smoker") else 0
    alco = 1 if st.checkbox("Drinks alcohol") else 0
    active = 1 if st.checkbox("Physically active", value=True) else 0

# ----------------------------------------------------------------------
# 3. Prediction
# ----------------------------------------------------------------------
if st.button("Predict risk", type="primary"):
    bmi = weight / (height / 100) ** 2
    row = {
        "gender": 2 if gender == "Male" else 1, "height": height, "weight": weight,
        "ap_hi": ap_hi, "ap_lo": ap_lo, "cholesterol": cholesterol, "gluc": gluc,
        "smoke": smoke, "alco": alco, "active": active, "bmi": bmi, "age_years": age,
    }
    X_input = pd.DataFrame([row])[feature_order]
    proba = float(model.predict_proba(X_input)[0, 1])

    st.subheader("Result")
    st.metric("Estimated CVD risk", f"{proba * 100:.1f}%")
    st.progress(min(proba, 1.0))
    if proba >= 0.5:
        st.error("Higher risk of cardiovascular disease — clinical follow-up suggested.")
    else:
        st.success("Lower risk of cardiovascular disease.")
    st.caption("Educational project only — not a medical diagnosis.")
