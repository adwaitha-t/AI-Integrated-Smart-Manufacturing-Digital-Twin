
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report

# Load sensor dataset
df = pd.read_csv("data/raw/cnc_sensor_data.csv")

# Select sensor features
features = [
    "temperature",
    "vibration",
    "spindle_speed",
    "torque",
    "tool_wear"
]

X = df[features]

# Initialize Isolation Forest
model = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42
)

# Train model and predict anomalies
df["anomaly_prediction"] = model.fit_predict(X)

# Convert predictions
df["anomaly_status"] = np.where(
    df["anomaly_prediction"] == -1,
    "Anomaly",
    "Normal"
)

# Calculate anomaly scores
df["anomaly_score"] = -model.decision_function(X)

# Display results
print("\n--- Anomaly Detection Results ---")
print(df["anomaly_status"].value_counts())

# Compare with simulated threshold labels
print("\n--- Comparison with Simulated Labels ---")
print(pd.crosstab(
    df["machine_status"],
    df["anomaly_status"]
))

# Save model
joblib.dump(model, "models/isolation_forest.pkl")

# Save results
df.to_csv(
    "data/processed/cnc_anomaly_results.csv",
    index=False
)

# Visualize anomalies
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="temperature",
    y="vibration",
    hue="anomaly_status",
    palette={
        "Normal": "blue",
        "Anomaly": "red"
    },
    alpha=0.6
)

plt.title("CNC Machine Anomaly Detection")
plt.xlabel("Temperature (°C)")
plt.ylabel("Vibration (mm/s)")
plt.tight_layout()
plt.show()

print("\nAnomaly detection completed successfully!")
print("Model saved successfully!")
