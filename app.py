import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("data.csv")

# Train model inside app
X = data[['Hours', 'Attendance', 'Previous_Score']]
y = data['Final_Score']

model = LinearRegression()
model.fit(X, y)

# UI
st.set_page_config(page_title="Student Predictor", page_icon="🎓")

st.markdown("<h1 style='text-align: center; color: #4CAF50;'>🎓 Student Performance Predictor</h1>", unsafe_allow_html=True)

st.write("### Enter Student Details")

# Inputs
hours = st.slider("📘 Study Hours", 0, 12, 5)
attendance = st.slider("📊 Attendance (%)", 0, 100, 75)
previous = st.slider("📝 Previous Score", 0, 100, 60)

# Prediction
if st.button("🚀 Predict"):
    prediction = model.predict([[hours, attendance, previous]])

    if prediction[0] >= 75:
        st.success(f"🌟 Excellent Performance! Score: {prediction[0]:.2f}")
    elif prediction[0] >= 50:
        st.info(f"🙂 Average Performance: {prediction[0]:.2f}")
    else:
        st.error(f"⚠️ Needs Improvement: {prediction[0]:.2f}")