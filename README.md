# 🏭 AI-Powered CNC Machine Digital Twin for Predictive Maintenance

An AI-powered manufacturing prototype that combines machine learning, sensor data analytics, anomaly detection, and interactive visualization to monitor CNC machine health and support predictive maintenance decisions.

## 📌 Project Overview

Manufacturing industries increasingly rely on smart manufacturing and Industry 4.0 technologies to improve equipment reliability, reduce unexpected downtime, and optimize maintenance operations.

This project develops a simulated CNC Machine Digital Twin that analyzes machine operating parameters, detects abnormal behaviour, classifies machine conditions, and displays machine health assessments through an interactive dashboard.

The system uses simulated industrial sensor readings to demonstrate how machine learning can support intelligent manufacturing operations.

## 🎯 Project Objectives

- Simulate CNC machine sensor data.
- Analyze machine operating conditions.
- Detect abnormal machine behaviour using unsupervised machine learning.
- Classify machine conditions using supervised machine learning.
- Visualize machine parameters through an interactive dashboard.
- Explore the application of Digital Twin technology in predictive maintenance.

## 🏗️ System Architecture

**Data Generation → Data Processing → Machine Learning → Machine Health Assessment → Dashboard**

1. **Sensor Simulation:** Generate CNC operating data.
2. **Data Analysis:** Perform exploratory data analysis and identify patterns.
3. **Anomaly Detection:** Apply Isolation Forest to identify unusual sensor readings.
4. **Predictive Maintenance Classification:** Use Random Forest to classify normal and warning conditions.
5. **Visualization:** Display sensor readings and model predictions using Streamlit.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Anomaly Detection | Isolation Forest |
| Classification | Random Forest |
| Model Persistence | Joblib |
| Dashboard | Streamlit |

## 📊 Sensor Parameters

The project simulates five CNC machine operating parameters:

| Parameter | Description |
|---|---|
| Temperature | Machine operating temperature (°C) |
| Vibration | Mechanical vibration (mm/s) |
| Spindle Speed | Rotational speed (RPM) |
| Torque | Machine operating torque (Nm) |
| Tool Wear | Accumulated simulated tool wear (minutes) |

The dataset contains **5,000 simulated sensor readings**.

## 🤖 Machine Learning Implementation

### 1. Anomaly Detection – Isolation Forest

An Isolation Forest model is used to identify unusual patterns in machine sensor readings.

- Input: Temperature, vibration, spindle speed, torque and tool wear.
- Number of estimators: 100.
- Selected contamination: 0.05.
- Output: Normal or Anomaly.

**Model optimization results:**

| Contamination | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0.03 | 97.33% | 53.68% | 69.19% |
| 0.05 | 86.40% | 79.41% | 82.76% |
| 0.07 | 70.29% | 90.44% | 79.10% |
| 0.10 | 52.20% | 95.96% | 67.62% |

The 0.05 configuration was selected based on its highest F1-score.

### 2. Predictive Maintenance Classification – Random Forest

A Random Forest classifier is trained to classify machine operating conditions as Normal or Warning.

- Number of estimators: 200.
- Maximum depth: 10.
- Class weighting: Balanced.
- Training/testing split: 80:20.
- Stratified train-test split.

**Evaluation results:**

| Metric | Result |
|---|---:|
| Accuracy | 99.9% |
| Warning Precision | 98% |
| Warning Recall | 100% (rounded) |
| Warning F1-score | 99% (rounded) |

The model uses simulated threshold-based warning labels. Therefore, these metrics measure agreement with the simulated labels and do not establish real-world CNC failure prediction accuracy.

## 📈 Interactive Digital Twin Dashboard

The Streamlit dashboard provides:

- Interactive sensor parameter controls.
- Machine temperature monitoring.
- Vibration monitoring.
- Spindle speed and torque monitoring.
- Tool wear monitoring.
- Isolation Forest anomaly detection.
- Random Forest maintenance classification.
- Machine health assessment.

The current dashboard uses manually adjustable sensor inputs rather than a live physical machine connection.

## 📁 Project Structure

