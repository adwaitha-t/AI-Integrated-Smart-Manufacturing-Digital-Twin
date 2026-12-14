
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest

df = pd.read_csv("data/raw/cnc_sensor_data.csv")

features = [
    "temperature",
    "vibration",
    "spindle_speed",
    "torque",
    "tool_wear"
]

X = df[features]

# Selected configuration
final_model = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42
)

final_model.fit(X)

joblib.dump(
    final_model,
    "models/isolation_forest_optimized.pkl"
)

print("Final anomaly detection model trained!")
print("Model saved successfully.")
