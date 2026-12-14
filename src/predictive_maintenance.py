
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load dataset
df = pd.read_csv("data/raw/cnc_sensor_data.csv")

# Select input features
features = [
    "temperature",
    "vibration",
    "spindle_speed",
    "torque",
    "tool_wear"
]

X = df[features]

# Target variable
y = (df["machine_status"] == "Warning").astype(int)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Initialize Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict machine condition
y_pred = model.predict(X_test)

# Evaluate model
print("\n--- Predictive Maintenance Results ---")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Warning"]
))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Warning"],
    yticklabels=["Normal", "Warning"]
)

plt.title("Predictive Maintenance Confusion Matrix")
plt.xlabel("Predicted Condition")
plt.ylabel("Actual Condition")
plt.tight_layout()

plt.savefig(
    "data/processed/maintenance_confusion_matrix.png"
)

plt.show()

# Feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\n--- Feature Importance ---")
print(importance)

# Visualize feature importance
plt.figure(figsize=(8, 5))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("CNC Machine Feature Importance")
plt.tight_layout()

plt.savefig(
    "data/processed/feature_importance.png"
)

plt.show()

# Save trained model
joblib.dump(
    model,
    "models/maintenance_classifier.pkl"
)

print("\nPredictive maintenance model trained successfully!")
print("Model saved in models/maintenance_classifier.pkl")
