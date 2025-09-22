import streamlit as st
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

MODEL_PATH = Path('models/final_model.pkl')
SCALER_PATH = Path('models/scaler.pkl')

st.title('Heart Disease Risk Predictor')

if not MODEL_PATH.exists():
    st.error('Model not found. Train the model first.')
    st.stop()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH) if SCALER_PATH.exists() else None

age = st.number_input('Age', 1, 120, 50)
sex = st.selectbox('Sex (0=female,1=male)', [0,1], index=1)
cp = st.number_input('Chest Pain Type (cp)', 0, 3, 0)
trestbps = st.number_input('Resting Blood Pressure (trestbps)', 80, 200, 120)
chol = st.number_input('Serum Cholesterol (chol)', 100, 600, 200)
fbs = st.selectbox('Fasting Blood Sugar >120 mg/dl (fbs)', [0,1], index=0)
restecg = st.number_input('Resting ECG (restecg)', 0, 2, 0)
thalach = st.number_input('Max Heart Rate (thalach)', 60, 220, 150)
exang = st.selectbox('Exercise Induced Angina (exang)', [0,1], index=0)
oldpeak = st.number_input('ST Depression (oldpeak)', 0.0, 6.0, 1.0, step=0.1)
slope = st.number_input('Slope of Peak Exercise ST (slope)', 0, 2, 1)
ca = st.number_input('Number of Major Vessels (ca)', 0, 4, 0)
thal = st.number_input('Thalassemia (thal)', 0, 3, 1)

if st.button('Predict'):
    # Load the columns used during training
    try:
        import json
        with open('data/cleaned/cleaned_heart.csv', 'r') as f:
            header = f.readline().strip().split(',')
        feature_columns = header[:-1]  # Exclude target column
    except Exception:
        feature_columns = ['age','sex','cp','trestbps','chol','fbs','restecg',
                           'thalach','exang','oldpeak','slope','ca','thal']

    input_df = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg,
                               thalach, exang, oldpeak, slope, ca, thal]],
                               columns=feature_columns)
    if scaler is not None:
        X = scaler.transform(input_df)
    else:
        X = input_df.values
    pred = model.predict(X)
    proba = model.predict_proba(X)[:,1]
    st.write('Prediction:', 'Heart Disease' if pred[0]==1 else 'No Heart Disease')
    # Fix NumPy deprecation warning by extracting scalar
    st.write('Probability (disease):', float(proba[0]))
