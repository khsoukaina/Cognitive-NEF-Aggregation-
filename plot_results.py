#!/usr/bin/env python3
"""
plot_results.py — Visualisation comparative Baseline vs AGG
Version 2026-02-26_v1

Usage (après avoir lancé les 4 runs) :
  python plot_results.py
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# =============================================================================
# CONFIG — chemins des run_summary.csv
# =============================================================================
RUNS = {
    "Baseline\nNominal":  "out_baseline_nominal/run_summary.csv",
    "AGG Dynamic\nNominal": "out_agg_nominal/run_summary.csv",
    "Baseline\nStress":   "out_baseline_stress/run_summary.csv",
    "AGG Dynamic\nStress":  "out_agg_stress/run_summary.csv",
}

COLORS = {
    "Baseline\nNominal":    "#4878CF",
    "AGG Dynamic\nNominal": "#6ACC65",
    "Baseline\nStress":     "#CF4848",
    "AGG Dynamic\nStress":  "#FF9F00",
}

OUT_PNG = "results_comparison.png"

# =============================================================================
# 1. CHARGEMENT DES DONNÉES
# =============================================================================
data = {}
for label, path in RUNS.items():
    p = Path(path)
    if not p.exists():
        print(f"[WARN] Fichier manquant : {path} — run ignoré")
        continue
    data[label] = pd.read_csv(p).iloc[0].to_dict()

if len(data) < 2:
    raise RuntimeError("Moins de 2 runs disponibles — lance d'abord les simulations.")

labels     = list(data.keys())
colors     = [COLORS[l] for l in labels]
is_agg     = ["AGG" in l for l in labels]

# =============================================================================
# 2. EXTRACTION DES MÉTRIQUES
# =============================================================================
nef_calls        = [data[l]["nef_calls"]      for l in labels]
total_reqs       = [data[l]["total_requests"] for l in labels]
psdb_viol        = [data[l]["psdb_viol_pct"]  for l in labels]
p95_e2e          = [data[l]["p95_e2e_ms"]     for l in labels]
p99_e2e          = [data[l]["p99_e2e_ms"]     for l in labels]
mean_batch       = [data[l].get("mean_batch", 1.0) for l in labels]

signaling_red = []
for l in labels:
    if "AGG" in l:
        nc   = data[l]["nef_calls"]
        tr   = data[l]["total_requests"]
        signaling_red.append((1 - nc / tr) * 100 if tr > 0 else 0.0)
    else:
        signaling_red.append(0.0)

# =============================================================================
# 3. FIGURE — 6 graphes
# =============================================================================
fig, axs = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle(
    "CNA — Cognitive NEF Aggregator\n"
    "Baseline vs AGG Dynamic  |  Nominal (100 UEs) & Stress (500 UEs)",
    fontsize=14, fontweight="bold", y=1.01,
)

x      = np.arange(len(labels))
width  = 0.55

# ------------------------------------------------------------------
# A. NEF Calls (signaling load)
# ------------------------------------------------------------------
ax = axs[0, 0]
bars = ax.bar(x, nef_calls, width, color=colors, edgecolor="white",
              linewidth=0.8, zorder=3)
ax.set_title("NEF Signaling Load\n(total NEF calls)", fontweight="bold")
ax.set_ylabel("NEF Calls")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.grid(axis="y", alpha=0.3, zorder=0)
for bar, val in zip(bars, nef_calls):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(nef_calls)*0.01,
            f"{val:,}", ha="center", va="bottom", fontsize=8, fontweight="bold")
# Annotations réduction
for i, (l, red) in enumerate(zip(labels, signaling_red)):
    if red > 0:
        ax.text(i, nef_calls[i] * 0.5, f"−{red:.1f}%",
                ha="center", va="center", fontsize=10,
                fontweight="bold", color="white")

# ------------------------------------------------------------------
# B. Signaling Reduction %
# ------------------------------------------------------------------
ax = axs[0, 1]
agg_labels = [l for l, a in zip(labels, is_agg) if a]
agg_red    = [r for r, a in zip(signaling_red, is_agg) if a]
agg_colors = [COLORS[l] for l in agg_labels]
bars = ax.bar(np.arange(len(agg_labels)), agg_red, width * 1.2,
              color=agg_colors, edgecolor="white", linewidth=0.8, zorder=3)
ax.set_title("Signaling Reduction\n(1 − NEF_calls/total_req) × 100",
             fontweight="bold")
ax.set_ylabel("Reduction (%)")
ax.set_ylim(0, 100)
ax.set_xticks(np.arange(len(agg_labels)))
ax.set_xticklabels(agg_labels, fontsize=9)
ax.axhline(70, color="gray", ls="--", lw=1.2, alpha=0.7,
           label="70% threshold")
ax.grid(axis="y", alpha=0.3, zorder=0)
ax.legend(fontsize=8)
for bar, val in zip(bars, agg_red):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1.5,
            f"{val:.1f}%", ha="center", va="bottom",
            fontsize=12, fontweight="bold")

# ------------------------------------------------------------------
# C. Mean Batch Size
# ------------------------------------------------------------------
ax = axs[0, 2]
bars = ax.bar(x, mean_batch, width, color=colors, edgecolor="white",
              linewidth=0.8, zorder=3)
ax.set_title("Mean Batch Size\n(avg requests per NEF call)",
             fontweight="bold")
ax.set_ylabel("Mean Batch")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.axhline(1.0, color="gray", ls=":", lw=1.5, alpha=0.7,
           label="Baseline (batch=1)")
ax.grid(axis="y", alpha=0.3, zorder=0)
ax.legend(fontsize=8)
for bar, val in zip(bars, mean_batch):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.05,
            f"{val:.2f}", ha="center", va="bottom",
            fontsize=9, fontweight="bold")

# ------------------------------------------------------------------
# D. PSDB Violation Rate
# ------------------------------------------------------------------
ax = axs[1, 0]
bars = ax.bar(x, psdb_viol, width, color=colors, edgecolor="white",
              linewidth=0.8, zorder=3)
ax.set_title("PSDB Violation Rate\n(%)", fontweight="bold")
ax.set_ylabel("Violation (%)")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.axhline(5.0, color="red", ls="--", lw=1.5, alpha=0.8,
           label="5% SLA threshold")
ax.grid(axis="y", alpha=0.3, zorder=0)
ax.legend(fontsize=8)
for bar, val in zip(bars, psdb_viol):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.05,
            f"{val:.1f}%", ha="center", va="bottom",
            fontsize=9, fontweight="bold")

# ------------------------------------------------------------------
# E. p95 E2E Latency
# ------------------------------------------------------------------
ax = axs[1, 1]
bars_p95 = ax.bar(x - 0.18, p95_e2e, 0.35, color=colors,
                   edgecolor="white", linewidth=0.8,
                   label="p95 E2E", zorder=3)
bars_p99 = ax.bar(x + 0.18, p99_e2e, 0.35, color=colors,
                   edgecolor="white", linewidth=0.8, alpha=0.5,
                   label="p99 E2E", zorder=3)
ax.set_title("E2E Latency\n(p95 and p99)", fontweight="bold")
ax.set_ylabel("Latency (ms)")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.grid(axis="y", alpha=0.3, zorder=0)
# Légende manuelle p95/p99
p95_patch = mpatches.Patch(facecolor="gray",        label="p95 E2E (solid)")
p99_patch = mpatches.Patch(facecolor="gray", alpha=0.5, label="p99 E2E (light)")
ax.legend(handles=[p95_patch, p99_patch], fontsize=8)
for bar, val in zip(bars_p95, p95_e2e):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 2,
            f"{val:.0f}", ha="center", va="bottom", fontsize=7)

# ------------------------------------------------------------------
# F. Trade-off : Signaling Reduction vs PSDB Violation
# ------------------------------------------------------------------
ax = axs[1, 2]
agg_viol  = [v for v, a in zip(psdb_viol, is_agg) if a]
base_viol = [v for v, a in zip(psdb_viol, is_agg) if not a]
agg_red_vals = [r for r, a in zip(signaling_red, is_agg) if a]

ax.scatter(agg_red_vals, agg_viol,
           s=200, c=agg_colors, edgecolors="black",
           linewidth=1.5, zorder=5)
for i, (l, red, viol) in enumerate(
    zip(agg_labels, agg_red_vals, agg_viol)
):
    ax.annotate(
        l.replace("\n", " "),
        (red, viol),
        textcoords="offset points",
        xytext=(8, 4),
        fontsize=8,
    )

# Zone acceptable
ax.axhline(5.0, color="red", ls="--", lw=1.2, alpha=0.7,
           label="5% SLA limit")
ax.axvspan(70, 100, alpha=0.08, color="green",
           label="Target reduction zone (>70%)")
ax.set_title("Trade-off\nSignaling Reduction vs PSDB Violations",
             fontweight="bold")
ax.set_xlabel("Signaling Reduction (%)")
ax.set_ylabel("PSDB Violation Rate (%)")
ax.set_xlim(60, 90)
ax.set_ylim(0, 8)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

# =============================================================================
# 4. SAUVEGARDE
# =============================================================================
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nViz sauvegardée → {OUT_PNG}")

# =============================================================================
# 5. RÉSUMÉ TEXTE
# =============================================================================
print("\n" + "="*60)
print("  RÉSUMÉ RÉSULTATS — CNA vs Baseline")
print("="*60)
for l in labels:
    d = data[l]
    red = (1 - d["nef_calls"]/d["total_requests"])*100 if "AGG" in l else 0
    print(f"\n  [{l.replace(chr(10),' ')}]")
    print(f"    total_req    : {d['total_requests']:>8,}")
    print(f"    nef_calls    : {d['nef_calls']:>8,}")
    print(f"    mean_batch   : {d.get('mean_batch', 1.0):>8.2f}")
    print(f"    sig_reduction: {red:>7.1f} %")
    print(f"    p95_e2e      : {d['p95_e2e_ms']:>7.1f} ms")
    print(f"    p99_e2e      : {d['p99_e2e_ms']:>7.1f} ms")
    print(f"    psdb_viol    : {d['psdb_viol_pct']:>7.1f} %")
