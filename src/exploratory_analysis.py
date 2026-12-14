
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load sensor dataset
df = pd.read_csv("data/raw/cnc_sensor_data.csv")

# Basic dataset information
print("\n--- Dataset Overview ---")
print(df.head())

print("\nDataset Shape:", df.shape)
print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# Machine status distribution
print("\nMachine Status:")
print(df["machine_status"].value_counts())

# Plot sensor distributions
sensor_columns = [
    "temperature",
    "vibration",
    "spindle_speed",
    "torque",
    "tool_wear"
]

for column in sensor_columns:
    plt.figure(figsize=(8, 4))
    sns.histplot(df[column], kde=True)
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

# Machine status visualization
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="machine_status")
plt.title("CNC Machine Operating Status")
plt.tight_layout()
plt.show()

# Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(
    df[sensor_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Sensor Correlation Heatmap")
plt.tight_layout()
plt.show()

# Sensor trends over time
df["timestamp"] = pd.to_datetime(df["timestamp"])

plt.figure(figsize=(12, 5))
plt.plot(df["timestamp"], df["temperature"])
plt.title("CNC Machine Temperature Over Time")
plt.xlabel("Timestamp")
plt.ylabel("Temperature (°C)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("\nEDA completed successfully!")
