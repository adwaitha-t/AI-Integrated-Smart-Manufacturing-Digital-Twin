
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="CNC Digital Twin",
    page_icon="🏭",
    layout="wide"
)

# Load trained models
anomaly_model = joblib.load(
    "models/isolation_forest_optimized.pkl"
)

maintenance_model = joblib.load(
    "models/maintenance_classifier.pkl"
)

st.title("🏭 AI-Powered CNC Machine Digital Twin")
st.caption("Industrial Machine Health Monitoring System")

st.divider()

# Sensor inputs
st.sidebar.header("Machine Sensor Inputs")

temperature = st.sidebar.slider(
    "Temperature (°C)", 30.0, 120.0, 65.0
)

vibration = st.sidebar.slider(
    "Vibration (mm/s)", 0.0, 10.0, 2.5
)

spindle_speed = st.sidebar.slider(
    "Spindle Speed (RPM)", 500, 3000, 1500
)

torque = st.sidebar.slider(
    "Torque (Nm)", 0.0, 120.0, 45.0
)

tool_wear = st.sidebar.slider(
    "Tool Wear (minutes)", 0.0, 100.0, 50.0
)

# Prepare sensor data
input_data = pd.DataFrame([{
    "temperature": temperature,
    "vibration": vibration,
    "spindle_speed": spindle_speed,
    "torque": torque,
    "tool_wear": tool_wear
}])

# Model predictions
anomaly_result = anomaly_model.predict(input_data)[0]

maintenance_result = maintenance_model.predict(input_data)[0]

anomaly_score = -anomaly_model.decision_function(input_data)[0]

# Dashboard metrics
st.subheader("Machine Sensor Monitoring")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Temperature", f"{temperature:.1f} °C")
col2.metric("Vibration", f"{vibration:.2f} mm/s")
col3.metric("Spindle Speed", f"{spindle_speed} RPM")
col4.metric("Torque", f"{torque:.1f} Nm")
col5.metric("Tool Wear", f"{tool_wear:.1f} min")

st.divider()

# Machine health status
st.subheader("AI-Based Machine Health Assessment")

col1, col2 = st.columns(2)

with col1:
    if anomaly_result == -1:
        st.error("Anomaly Detected")
    else:
        st.success("No Anomaly Detected")

    st.metric("Anomaly Score", f"{anomaly_score:.4f}")

with col2:
    if maintenance_result == 1:
        st.warning("Maintenance Inspection Recommended")
    else:
        st.success("Normal Operating Condition")

st.divider()

st.subheader("Sensor Readings")

st.bar_chart(input_data.T.rename(columns={0: "Current Reading"}))

st.caption(
    "Predictions are based on simulated training data. "
    "Not validated for actual industrial machine control."
)
