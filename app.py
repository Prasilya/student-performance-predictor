import streamlit as st
import pandas as pd
import pickle

# Load model
import os

model_path = os.path.join(os.getcwd(), "model.pkl")

with open(model_path, "rb") as f:
    model = pickle.load(f)

st.title("🎓 Student Performance Predictor")

st.write("Enter student details:")

# Inputs
hours = st.slider("Study Hours", 0, 12, 5)
attendance = st.slider("Attendance (%)", 0, 100, 75)
previous = st.slider("Previous Score", 0, 100, 60)

# Prediction
if st.button("Predict"):
    prediction = model.predict([[hours, attendance, previous]])

    if prediction[0] >= 75:
        st.success(f"Excellent! Score: {prediction[0]:.2f}")
    elif prediction[0] >= 50:
        st.info(f"Average Score: {prediction[0]:.2f}")
    else:
        st.error(f"Needs Improvement: {prediction[0]:.2f}")