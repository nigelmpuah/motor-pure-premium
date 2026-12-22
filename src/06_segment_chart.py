import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

seg = pd.read_csv("reports/segment_summary.csv")
age = seg[seg["segment_type"] == "VehAgeBand"].copy()
age["_o"] = age["segment"].map({"0-1": 1, "2-5": 2, "6-10": 3, "11-20": 4, "20+": 5})
age = age.sort_values("_o")

fig, ax = plt.subplots(figsize=(8, 4.5))
x = range(len(age))
w = 0.25
ax.bar([i - w for i in x], age["observed_rate"], width=w, label="Observed")
ax.bar(x, age["glm_rate"], width=w, label="GLM v1")
ax.bar([i + w for i in x], age["xgb_rate"], width=w, label="XGBoost v1")
ax.set_xticks(list(x))
ax.set_xticklabels(age["segment"])
ax.set_ylabel("Loss per vehicle-year")
ax.set_title("Model difference by vehicle-age band (test split)\nNot a filed or approved rate change")
ax.legend()
plt.tight_layout()
plt.savefig("reports/powerbi_screenshot.png", dpi=150)
print("wrote reports/powerbi_screenshot.png")
