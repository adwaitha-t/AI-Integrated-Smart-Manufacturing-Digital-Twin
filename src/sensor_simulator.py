
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Reproducibility
np.random.seed(42)

# Number of sensor readings
NUM_READINGS = 5000

# Generate timestamps
start_time = datetime.now()
timestamps = [
    start_time + timedelta(seconds=i * 10)
    for i in range(NUM_READINGS)
]

# Simulate CNC machine sensor readings
data = {
    "timestamp": timestamps,
    "temperature": np.random.normal(65, 5, NUM_READINGS),
    "vibration": np.random.normal(2.5, 0.5, NUM_READINGS),
    "spindle_speed": np.random.normal(1500, 100, NUM_READINGS),
    "torque": np.random.normal(45, 8, NUM_READINGS),
    "tool_wear": np.linspace(0, 100, NUM_READINGS)
}

df = pd.DataFrame(data)

# Introduce abnormal operating conditions
df.loc[4000:4200, "temperature"] += 25
df.loc[4000:4200, "vibration"] += 3
df.loc[4500:4600, "torque"] += 30

# Determine machine status using illustrative thresholds
df["machine_status"] = np.where(
    (df["temperature"] > 85) |
    (df["vibration"] > 4.5) |
    (df["torque"] > 70),
    "Warning",
    "Normal"
)

# Save dataset
df.to_csv("data/raw/cnc_sensor_data.csv", index=False)

print("CNC sensor data generated successfully!")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nMachine status distribution:")
print(df["machine_status"].value_counts())
