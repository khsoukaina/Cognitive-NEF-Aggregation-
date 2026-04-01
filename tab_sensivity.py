import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("sensitivity_alpha_results.csv")

# Garde seulement les deltas (exclut baseline)
df_plot = df[df["Config"] != "baseline"].copy()

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
scenarios  = ["S2", "S4"]
titles     = ["S2 — VR Standard", "S4 — XR Fast Core"]
colors     = {
    "qos_boost +20%": "#E53935", "qos_boost -20%": "#EF9A9A",
    "pose_ul +20%":   "#FB8C00", "pose_ul -20%":   "#FFCC80",
    "video_dl +20%":  "#43A047", "video_dl -20%":  "#A5D6A7",
}

for ax, sc_id, title in zip(axes, scenarios, titles):
    sub     = df_plot[df_plot["Scenario"] == sc_id].sort_values("Config")
    configs = sub["Config"].tolist()
    deltas  = sub["ΔMiss (pp)"].tolist()
    bar_colors = [colors.get(c, "#90A4AE") for c in configs]
    
    bars = ax.barh(configs, deltas, color=bar_colors, edgecolor="white", height=0.6)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(title, fontweight="bold", fontsize=13)
    ax.set_xlabel("ΔMiss Rate (pp vs baseline)")
    
    for bar, val in zip(bars, deltas):
        ax.text(val + (0.01 if val >= 0 else -0.01),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.2f}", va="center",
                ha="left" if val >= 0 else "right",
                fontsize=10, fontweight="bold")

plt.suptitle("Sensitivity of αs (SERVICE_NEF_FACTOR) to ±20% Perturbation",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("fig_sensitivity_alpha.png", dpi=150, bbox_inches="tight")
print("  PNG → fig_sensitivity_alpha.png")