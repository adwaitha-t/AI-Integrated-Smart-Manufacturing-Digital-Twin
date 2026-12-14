
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/model_comparison.csv")

metrics = ["Precision", "Recall", "F1_Score"]

df.plot(
    x="Contamination",
    y=metrics,
    kind="bar",
    figsize=(10, 6)
)

plt.title("Isolation Forest Model Comparison")
plt.xlabel("Contamination Level")
plt.ylabel("Performance Score")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig("data/processed/model_comparison.png")
plt.show()
