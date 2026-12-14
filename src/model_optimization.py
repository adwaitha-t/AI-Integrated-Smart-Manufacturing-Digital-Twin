
import pandas as pd
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

df = pd.read_csv("data/raw/cnc_sensor_data.csv")

features = [
    "temperature",
    "vibration",
    "spindle_speed",
    "torque",
    "tool_wear"
]

X = df[features]

y_true = (df["machine_status"] == "Warning").astype(int)

contamination_values = [0.03, 0.05, 0.07, 0.10]

results = []

for contamination in contamination_values:

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42
    )

    predictions = model.fit_predict(X)

    y_pred = (predictions == -1).astype(int)

    results.append({
        "Contamination": contamination,
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1_Score": f1_score(y_true, y_pred)
    })

results_df = pd.DataFrame(results)

print("\n--- Model Optimization Results ---")
print(results_df.round(4))

results_df.to_csv(
    "data/processed/model_comparison.csv",
    index=False
)
