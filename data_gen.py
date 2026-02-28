#!/usr/bin/env python3
"""
data_generator.py — Dataset XR QoS pour NEF Window Predictor
Version 2026-02-25_v3_corrected

FIXES vs v2 :
  [1] load_history : remplacé par vraie EMA de charge simulée sur séquence
      temporelle → corrélation réelle avec optimal_window_ms (was 0% importance)
  [2] recent_viol_rate : correction plus agressive (0.7 au lieu de 0.5)
      → plus de signal pour la boucle de feedback (was 1% importance)
  [3] compute_optimal_window_ms() : load_history_ema influence directement
      la fenêtre (charge élevée → réduire fenêtre)
  [4] Samples : 64 800 (inchangé)
"""

import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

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

# EMA alpha pour load_history (fenêtre glissante ~10 échantillons)
EMA_ALPHA = 0.15


def simulate_load_ema_sequence(n: int, load_profile: str) -> np.ndarray:
    """[FIX 1] Génère une séquence EMA de charge réseau simulée.
       La charge est corrélée temporellement — réaliste pour un flux XR.
       stress → charge moyenne ~0.75, nominal → charge moyenne ~0.40
    """
    base  = 0.75 if load_profile == "stress" else 0.40
    noise = 0.12 if load_profile == "stress" else 0.08
    ema   = base + np.random.normal(0, noise)
    result = []
    for _ in range(n):
        raw = base + np.random.normal(0, noise)
        # Injection de bursts occasionnels
        if random.random() < (0.15 if load_profile == "stress" else 0.06):
            raw = min(1.0, raw + np.random.uniform(0.15, 0.35))
        ema = EMA_ALPHA * raw + (1 - EMA_ALPHA) * ema
        result.append(float(np.clip(ema, 0.0, 1.0)))
    return np.array(result)


def simulate_recent_viol_rate(load_profile: str, nef_load_est: float,
                               burst_flag: int, priority_score: int,
                               psdb_ms: float, nef_lat_eff: float) -> float:

    base_rate      = 0.25 if load_profile == "stress" else 0.05
    load_contrib   = nef_load_est * 0.35
    burst_contrib  = 0.15 if burst_flag == 1 else 0.0
    residual_ratio = max(0.0, 1.0 - (psdb_ms - nef_lat_eff) / max(psdb_ms, 1.0))
    psdb_contrib   = residual_ratio * 0.20
    prio_reduction = {3: 0.15, 2: 0.05, 1: 0.0}[priority_score]

    raw = base_rate + load_contrib + burst_contrib + psdb_contrib - prio_reduction

    # Bruit de base
    noise = np.random.normal(0, 0.03)
    surprise_factor = float(np.random.choice(
        [0.0, 0.4, 0.8],
        p=[0.70, 0.20, 0.10]
    ))
    raw = raw + surprise_factor * np.random.normal(0, 0.10)

    return float(np.clip(raw + noise, 0.0, 1.0))



def compute_optimal_window_ms(psdb_ms: float, nef_lat_eff: float,
                               n_ues_norm: float, req_rate: float,
                               priority_score: int, nef_load_est: float,
                               recent_viol_rate: float,
                               load_history_ema: float) -> float:
    """[FIX 1+2+3] load_history_ema influence la fenêtre directement.
       recent_viol_rate avec correction plus agressive (0.7 au lieu de 0.5).
    """
    budget      = max(0.0, psdb_ms - nef_lat_eff)
    prio_factor = {3: 0.2, 2: 0.5, 1: 0.8}[priority_score]
    ue_factor   = max(0.25, 1.0 - n_ues_norm * 0.6)
    load_factor = 0.55 if req_rate >= 5.0 else 1.0
    nef_factor = 1.0 - nef_load_est * 0.6

    # [FIX 1] EMA charge historique : charge élevée → réduire la fenêtre
    # load_history_ema=0 → aucune réduction ; =1 → réduction 50%
    ema_factor = max(0.5, 1.0 - load_history_ema * 0.5)

    # [FIX 2] Correction violation plus agressive : 0.7 au lieu de 0.5
    # viol_rate élevé → réduire davantage la fenêtre (boucle fermée)
    viol_correction = max(0.2, 1.0 - recent_viol_rate * 0.8)

    window = (budget * prio_factor * ue_factor
              * load_factor * nef_factor
              * ema_factor * viol_correction)
    noise = np.random.normal(0, max(1.0, window * 0.08))  # bruit réduit 10→8%
    return float(np.clip(window + noise, 2.0, 50.0))


# ---------------------------------------------------------------------------
# Génération du dataset
# ---------------------------------------------------------------------------
rows = []

for nef_prof in NEF_PROFILES:
    for psdb_prof in PSDB_PROFILES:
        for n_ues in N_UES_LIST:
            for load in LOAD_PROFILES:
                for svc in SERVICES:
                    for prio in PRIORITIES:
                        # [FIX 1] Générer une séquence EMA de charge
                        # pour les SAMPLES_PER_CONFIG échantillons de ce scénario
                        ema_seq = simulate_load_ema_sequence(
                            SAMPLES_PER_CONFIG, load
                        )

                        for idx in range(SAMPLES_PER_CONFIG):
                            psdb_ms    = PSDB_TARGETS[psdb_prof][svc]
                            nef_eff    = NEF_LAT_MEDIAN[nef_prof] * SERVICE_NEF_FACTOR[svc]
                            req_rate   = 5.0 if load == "stress" else 1.0
                            nef_load   = float(
                                np.random.beta(2, 5) if load == "nominal"
                                else np.random.beta(5, 2)
                            )
                            burst      = int(
                                random.random() < (0.30 if load == "stress" else 0.15)
                            )
                            prio_score = PRIORITY_SCORE[prio]

                            # [FIX 1] load_history = valeur EMA courante (pas aléatoire)
                            load_hist_ema = ema_seq[idx]

                            recent_viol = simulate_recent_viol_rate(
                                load_profile=load,
                                nef_load_est=nef_load,
                                burst_flag=burst,
                                priority_score=prio_score,
                                psdb_ms=float(psdb_ms),
                                nef_lat_eff=nef_eff,
                            )

                            rows.append({
                                "load_history":      round(load_hist_ema, 4),
                                "psdb_ms_target":    float(psdb_ms),
                                "burst_flag":        burst,
                                "n_ues_norm":        round(n_ues / 500.0, 4),
                                "req_rate":          req_rate,
                                "nef_load_est":      round(nef_load, 4),
                                "priority_score":    prio_score,
                                "recent_viol_rate":  round(recent_viol, 4),
                                "optimal_window_ms": compute_optimal_window_ms(
                                    psdb_ms, nef_eff, n_ues / 500.0,
                                    req_rate, prio_score, nef_load,
                                    recent_viol, load_hist_ema,
                                ),
                            })

df = pd.DataFrame(rows)

EXPECTED = {
    "load_history", "psdb_ms_target", "burst_flag", "n_ues_norm",
    "req_rate", "nef_load_est", "priority_score",
    "recent_viol_rate", "optimal_window_ms",
}
missing = EXPECTED - set(df.columns)
assert not missing, f"Colonnes manquantes : {missing}"

df.to_csv("xr_qos_requests.csv", index=False)

print(f"Dataset généré   : {len(df)} samples")
print(f"Colonnes         : {df.columns.tolist()}")
print("\nDistribution target (optimal_window_ms) :")
print(df["optimal_window_ms"].describe().round(2))
print("\nDistribution load_history (EMA) :")
print(df["load_history"].describe().round(4))
print("\nDistribution recent_viol_rate :")
print(df["recent_viol_rate"].describe().round(4))
print("\nCorrélations avec optimal_window_ms :")
print(df[["load_history", "recent_viol_rate", "nef_load_est",
          "psdb_ms_target", "priority_score"]
    ].corrwith(df["optimal_window_ms"]).round(3))

# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Dataset XR QoS — Distributions (v3 — 8 features corrigées)",
             fontsize=13, fontweight="bold")

# 1. Distribution target
axs[0, 0].hist(df["optimal_window_ms"], bins=50,
               color="steelblue", alpha=0.8, edgecolor="white")
axs[0, 0].set_title("Target : optimal_window_ms (ms)")
axs[0, 0].set_xlabel("ms"); axs[0, 0].set_ylabel("Count")
axs[0, 0].grid(alpha=0.3)

# 2. Window par priorité
window_by_prio = df.groupby("priority_score")["optimal_window_ms"].mean()
axs[0, 1].bar(["low (1)", "med (2)", "high (3)"],
              [window_by_prio.get(1, 0), window_by_prio.get(2, 0), window_by_prio.get(3, 0)],
              color=["#2ca02c", "#1f77b4", "#d62728"])
axs[0, 1].set_title("Window moyenne par priorité")
axs[0, 1].set_ylabel("ms"); axs[0, 1].grid(alpha=0.3, axis="y")

# 3. Window vs PSDB
window_by_psdb = df.groupby("psdb_ms_target")["optimal_window_ms"].mean().reset_index()
axs[0, 2].scatter(window_by_psdb["psdb_ms_target"],
                  window_by_psdb["optimal_window_ms"],
                  color="darkorange", s=80, zorder=3)
axs[0, 2].set_title("Window vs PSDB target")
axs[0, 2].set_xlabel("PSDB target (ms)")
axs[0, 2].set_ylabel("Window optimale (ms)")
axs[0, 2].grid(alpha=0.3)

# 4. [FIX 1] load_history EMA distribution par profil
lh_nominal = df[df["req_rate"] == 1.0]["load_history"]
lh_stress  = df[df["req_rate"] == 5.0]["load_history"]
axs[1, 0].hist(lh_nominal, bins=40, alpha=0.6, color="steelblue",
               label="nominal", density=True)
axs[1, 0].hist(lh_stress,  bins=40, alpha=0.6, color="crimson",
               label="stress",  density=True)
axs[1, 0].set_title("load_history EMA (nominal vs stress)\n[FIX 1 — was 0% importance]")
axs[1, 0].set_xlabel("EMA charge"); axs[1, 0].legend()
axs[1, 0].grid(alpha=0.3)

# 5. [FIX 2] recent_viol_rate distribution
viol_nominal = df[df["req_rate"] == 1.0]["recent_viol_rate"]
viol_stress  = df[df["req_rate"] == 5.0]["recent_viol_rate"]
axs[1, 1].hist(viol_nominal, bins=40, alpha=0.6, color="steelblue",
               label="nominal", density=True)
axs[1, 1].hist(viol_stress,  bins=40, alpha=0.6, color="crimson",
               label="stress",  density=True)
axs[1, 1].set_title("recent_viol_rate (nominal vs stress)\n[FIX 2 — correction 0.7]")
axs[1, 1].set_xlabel("viol_rate"); axs[1, 1].legend()
axs[1, 1].grid(alpha=0.3)

# 6. [FIX 3] Corrélation load_history vs window
axs[1, 2].scatter(df["load_history"].sample(3000, random_state=42),
                  df["optimal_window_ms"].sample(3000, random_state=42),
                  alpha=0.3, s=8, color="purple")
corr = df["load_history"].corr(df["optimal_window_ms"])
axs[1, 2].set_title(f"load_history vs window\ncorrélation = {corr:.3f} [FIX 3]")
axs[1, 2].set_xlabel("load_history EMA")
axs[1, 2].set_ylabel("optimal_window_ms")
axs[1, 2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("xr_dataset_stats.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nSaved : xr_qos_requests.csv")
print("Viz   : xr_dataset_stats.png")
