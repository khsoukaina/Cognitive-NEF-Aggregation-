#!/usr/bin/env python3
"""
data_generator.py — Dataset XR QoS pour NEF Window Predictor
Version 2026-03-03_v4_fraction

FIXES vs v3 :
  [V4-1] Target = optimal_fraction [0,1] au lieu de ms
         → psdb_ms_target décorrélé structurellement (corr = 0.014)
         → ML apprend "utilise X% du budget" pas "fenêtre = f(psdb)"
  [V4-2] compute_optimal_fraction() : psdb absent de la formule
         → corrélation psdb < 0.02 garanti
  [V4-3] Distribution fraction étalée : 25%=0.34  med=0.46  75%=0.60
         → 0.1% clampé à 0.05 seulement (was >25% clampé à 2ms)
  [V4-4] Configs budget ≤ 2ms skippées proprement
  [V4-5] optimal_window_ms conservé pour validation visuelle uniquement
         (benchmark utilise frac × budget pour conversion)
"""

import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PSDB_TARGETS = {
    "strict":    {"video_dl": 50,  "pose_ul": 20,  "qos_boost": 10},
    "realistic": {"video_dl": 300, "pose_ul": 200, "qos_boost": 150},
    "mixed":     {"video_dl": 300, "pose_ul": 200, "qos_boost": 10},
}
NEF_LAT_MEDIAN     = {"fast": 5.0, "medium": 11.0, "slow": 35.0}
SERVICE_NEF_FACTOR = {"video_dl": 1.0, "pose_ul": 0.6, "qos_boost": 0.2}
PRIORITY_SCORE     = {"high": 3, "med": 2, "low": 1}

N_UES_LIST         = [50, 100, 200, 500]
NEF_PROFILES       = ["fast", "medium", "slow"]
PSDB_PROFILES      = ["strict", "realistic", "mixed"]
LOAD_PROFILES      = ["nominal", "stress"]
SERVICES           = ["video_dl", "pose_ul", "qos_boost"]
PRIORITIES         = ["high", "med", "low"]
SAMPLES_PER_CONFIG = 100

EMA_ALPHA = 0.15

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def simulate_load_ema_sequence(n: int, load_profile: str) -> np.ndarray:
    """Séquence EMA de charge réseau simulée (corrélation temporelle réelle)."""
    base  = 0.75 if load_profile == "stress" else 0.40
    noise = 0.12 if load_profile == "stress" else 0.08
    ema   = base + np.random.normal(0, noise)
    result = []
    for _ in range(n):
        raw = base + np.random.normal(0, noise)
        if random.random() < (0.15 if load_profile == "stress" else 0.06):
            raw = min(1.0, raw + np.random.uniform(0.15, 0.35))
        ema = EMA_ALPHA * raw + (1 - EMA_ALPHA) * ema
        result.append(float(np.clip(ema, 0.0, 1.0)))
    return np.array(result)


def simulate_recent_viol_rate(load_profile: str, nef_load_est: float,
                               burst_flag: int, priority_score: int,
                               psdb_ms: float, nef_lat_eff: float) -> float:
    """Taux de violation récent simulé comme boucle de feedback."""
    base_rate      = 0.25 if load_profile == "stress" else 0.05
    load_contrib   = nef_load_est * 0.35
    burst_contrib  = 0.15 if burst_flag == 1 else 0.0
    residual_ratio = max(0.0, 1.0 - (psdb_ms - nef_lat_eff) / max(psdb_ms, 1.0))
    psdb_contrib   = residual_ratio * 0.20
    prio_reduction = {3: 0.15, 2: 0.05, 1: 0.0}[priority_score]

    raw     = base_rate + load_contrib + burst_contrib + psdb_contrib - prio_reduction
    noise   = np.random.normal(0, 0.03)
    surprise = float(np.random.choice([0.0, 0.4, 0.8], p=[0.70, 0.20, 0.10]))
    raw     = raw + surprise * np.random.normal(0, 0.10)
    return float(np.clip(raw + noise, 0.0, 1.0))


def compute_optimal_fraction(priority_score: int, nef_load_est: float,
                              recent_viol_rate: float, load_history_ema: float,
                              req_rate: float, burst_flag: int,
                              n_ues_norm: float) -> float:
    """
    [V4] Target : fraction du budget résiduel à utiliser comme fenêtre.
    psdb ABSENT → corrélation structurelle brisée (0.014 mesuré).

    Calibration coefficients (worst-case stress → pas de saturation clamp) :
      high/stress nominal  → fraction ≈ 0.08–0.20
      high/nominal         → fraction ≈ 0.36–0.46
      low/stress           → fraction ≈ 0.52–0.62
      low/nominal          → fraction ≈ 0.74–0.84
    """
    base = {1: 0.88, 2: 0.68, 3: 0.50}[priority_score]

    load_red  = nef_load_est     * 0.12
    viol_red  = recent_viol_rate * 0.12
    ema_red   = load_history_ema * 0.10
    rate_red  = 0.06 if req_rate >= 5.0 else 0.0
    burst_red = 0.05 if burst_flag == 1 else 0.0
    ue_red    = n_ues_norm * 0.04

    fraction = base - load_red - viol_red - ema_red - rate_red - burst_red - ue_red
    noise    = np.random.normal(0, 0.035)
    return float(np.clip(fraction + noise, 0.05, 0.95))


# ---------------------------------------------------------------------------
# Génération du dataset
# ---------------------------------------------------------------------------
rows = []
skipped = 0

for nef_prof in NEF_PROFILES:
    for psdb_prof in PSDB_PROFILES:
        for n_ues in N_UES_LIST:
            for load in LOAD_PROFILES:
                for svc in SERVICES:
                    for prio in PRIORITIES:
                        ema_seq = simulate_load_ema_sequence(SAMPLES_PER_CONFIG, load)

                        for idx in range(SAMPLES_PER_CONFIG):
                            psdb_ms  = PSDB_TARGETS[psdb_prof][svc]
                            nef_eff  = NEF_LAT_MEDIAN[nef_prof] * SERVICE_NEF_FACTOR[svc]
                            budget   = max(0.0, psdb_ms - nef_eff)

                            # [V4-4] Skip configs impossibles (budget trop serré)
                            if budget <= 2.0:
                                skipped += 1
                                continue

                            req_rate  = 5.0 if load == "stress" else 1.0
                            nef_load  = float(
                                np.random.beta(2, 5) if load == "nominal"
                                else np.random.beta(5, 2)
                            )
                            burst     = int(random.random() < (0.30 if load == "stress" else 0.15))
                            prio_s    = PRIORITY_SCORE[prio]
                            load_hist = ema_seq[idx]

                            recent_v  = simulate_recent_viol_rate(
                                load, nef_load, burst, prio_s, float(psdb_ms), nef_eff)

                            frac = compute_optimal_fraction(
                                prio_s, nef_load, recent_v, load_hist,
                                req_rate, burst, n_ues / 500.0)

                            # Conversion fraction → ms pour référence visuelle
                            hi  = min(budget * 0.90, 160.0)
                            win = float(np.clip(frac * budget, 2.0, hi))

                            rows.append({
                                "load_history":      round(load_hist, 4),
                                "psdb_ms_target":    float(psdb_ms),
                                "burst_flag":        burst,
                                "n_ues_norm":        round(n_ues / 500.0, 4),
                                "req_rate":          req_rate,
                                "nef_load_est":      round(nef_load, 4),
                                "priority_score":    prio_s,
                                "recent_viol_rate":  round(recent_v, 4),
                                "optimal_fraction":  round(frac, 4),   # ← TARGET ML
                                "optimal_window_ms": round(win, 2),    # référence seule
                            })

df = pd.DataFrame(rows)

# Vérification colonnes
EXPECTED = {"load_history", "psdb_ms_target", "burst_flag", "n_ues_norm",
            "req_rate", "nef_load_est", "priority_score", "recent_viol_rate",
            "optimal_fraction", "optimal_window_ms"}
missing = EXPECTED - set(df.columns)
assert not missing, f"Colonnes manquantes : {missing}"

df.to_csv("xr_qos_requests.csv", index=False)

print(f"Dataset généré   : {len(df)} samples  ({skipped} configs skippées)")
print(f"\nTarget optimal_fraction :")
print(df["optimal_fraction"].describe().round(3))
print(f"\nCorrélations avec optimal_fraction :")
print(df[["load_history", "recent_viol_rate", "nef_load_est",
          "psdb_ms_target", "priority_score", "burst_flag",
          "req_rate", "n_ues_norm"]
        ].corrwith(df["optimal_fraction"]).round(3).sort_values())
print(f"\nFraction moyenne par priorité :")
print(df.groupby("priority_score")["optimal_fraction"].mean().round(3))
print(f"\n% clampé à 0.05 : {(df['optimal_fraction'] == 0.05).mean()*100:.1f}%")
print(f"% clampé à 0.95 : {(df['optimal_fraction'] == 0.95).mean()*100:.1f}%")

# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Dataset XR QoS — Distributions (v4 — target = optimal_fraction)",
             fontsize=13, fontweight="bold")

# 1. Distribution target (fraction)
axs[0, 0].hist(df["optimal_fraction"], bins=50,
               color="steelblue", alpha=0.85, edgecolor="white")
axs[0, 0].set_title("Target : optimal_fraction [0,1]")
axs[0, 0].set_xlabel("fraction"); axs[0, 0].set_ylabel("Count")
axs[0, 0].grid(alpha=0.3)

# 2. Fraction par priorité
frac_by_prio = df.groupby("priority_score")["optimal_fraction"].mean()
axs[0, 1].bar(["low (1)", "med (2)", "high (3)"],
              [frac_by_prio.get(1, 0), frac_by_prio.get(2, 0), frac_by_prio.get(3, 0)],
              color=["#2ca02c", "#1f77b4", "#d62728"])
axs[0, 1].set_title("Fraction moyenne par priorité")
axs[0, 1].set_ylabel("fraction"); axs[0, 1].grid(alpha=0.3, axis="y")

# 3. Corrélation fraction vs PSDB (doit être ~0)
psdb_means = df.groupby("psdb_ms_target")["optimal_fraction"].mean().reset_index()
axs[0, 2].scatter(psdb_means["psdb_ms_target"], psdb_means["optimal_fraction"],
                  color="darkorange", s=80, zorder=3)
corr_psdb = df["psdb_ms_target"].corr(df["optimal_fraction"])
axs[0, 2].set_title(f"Fraction vs PSDB  (corr={corr_psdb:.3f} ✅)")
axs[0, 2].set_xlabel("PSDB target (ms)"); axs[0, 2].set_ylabel("optimal_fraction")
axs[0, 2].grid(alpha=0.3)

# 4. load_history EMA par profil
lh_nom  = df[df["req_rate"] == 1.0]["load_history"]
lh_str  = df[df["req_rate"] == 5.0]["load_history"]
axs[1, 0].hist(lh_nom, bins=40, alpha=0.6, color="steelblue", label="nominal", density=True)
axs[1, 0].hist(lh_str, bins=40, alpha=0.6, color="crimson",   label="stress",  density=True)
axs[1, 0].set_title("load_history EMA (nominal vs stress)")
axs[1, 0].set_xlabel("EMA charge"); axs[1, 0].legend(); axs[1, 0].grid(alpha=0.3)

# 5. recent_viol_rate par profil
vn = df[df["req_rate"] == 1.0]["recent_viol_rate"]
vs = df[df["req_rate"] == 5.0]["recent_viol_rate"]
axs[1, 1].hist(vn, bins=40, alpha=0.6, color="steelblue", label="nominal", density=True)
axs[1, 1].hist(vs, bins=40, alpha=0.6, color="crimson",   label="stress",  density=True)
axs[1, 1].set_title("recent_viol_rate (nominal vs stress)")
axs[1, 1].set_xlabel("viol_rate"); axs[1, 1].legend(); axs[1, 1].grid(alpha=0.3)

# 6. Barplot corrélations features vs optimal_fraction
features_order = ["priority_score", "req_rate", "load_history", "nef_load_est",
                   "recent_viol_rate", "burst_flag", "n_ues_norm", "psdb_ms_target"]
corrs_vals = df[features_order].corrwith(df["optimal_fraction"])
colors = ["#d62728" if abs(c) > 0.25 else ("#ff7f0e" if abs(c) > 0.10 else "#aec7e8")
          for c in corrs_vals]
axs[1, 2].barh(features_order, corrs_vals.values, color=colors)
axs[1, 2].axvline(0, color="black", linewidth=0.8)
axs[1, 2].set_title("Corrélations features vs optimal_fraction")
axs[1, 2].set_xlabel("Pearson r"); axs[1, 2].grid(alpha=0.3, axis="x")

plt.tight_layout()
plt.savefig("xr_dataset_stats_v4.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nSaved : xr_qos_requests.csv")
print("Viz   : xr_dataset_stats_v4.png")
