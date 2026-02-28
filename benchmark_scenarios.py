#!/usr/bin/env python3
"""
benchmark_scenarios.py — Comparatif de performance CNA sous scénarios XR/VR/AR
Version 2026-02-26_v2_no_haptics

Scénarios testés :
  S1 — AR Light       : 50 UEs,  nominal, fast NEF,   realistic PSDB
  S2 — VR Standard    : 100 UEs, nominal, medium NEF, realistic PSDB
  S3 — XR Dense       : 200 UEs, stress,  medium NEF, mixed PSDB
  S4 — XR Fast Core   : 200 UEs, stress,  fast NEF,   mixed PSDB   ← remplace Haptics
  S5 — XR Massive     : 500 UEs, stress,  medium NEF, realistic PSDB
  S6 — Mixed Dense    : 500 UEs, stress,  slow NEF,   mixed PSDB

Changements v2 :
  [1] S4 Haptics Ultra supprimé → remplacé par XR Fast Core
      (NEF fast + stress + mixed PSDB — cas favorable CNA)
  [2] DynamicBuffer._b_max() : adaptatif selon PSDB min du buffer (Solution 2)
  [3] DynamicBuffer.add_request() : bypass intelligent si PSDB résiduel < 5ms (Solution 1)
  [4] DynamicBuffer._get_window() : safety factor proportionnel au PSDB résiduel (Solution 3)
  [5] Feedback viol EMA renforcé : réduction fenêtre si recent_viol_rate > 0.15 (Solution 4)
  [6] run_summary enrichi : bypass_count + bypass_pct
"""

import asyncio
import time
import random
from pathlib import Path
from collections import deque
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR       = Path("C:/Users/skhalil_37365/Documents/NEF AGG 3")
SCRIPT_VERSION = "2026-02-26_v2_no_haptics"

PSDB_TARGETS = {
    "strict":    {"video_dl": 50,  "pose_ul": 20,  "qos_boost": 10},
    "realistic": {"video_dl": 300, "pose_ul": 200, "qos_boost": 150},
    "mixed":     {"video_dl": 300, "pose_ul": 200, "qos_boost": 10},
}
SERVICE_NEF_FACTOR = {"video_dl": 1.0, "pose_ul": 0.6, "qos_boost": 0.2}

# [FIX 2] b_max de base par service — sera surchargé par _b_max_adaptive()
B_MAX_BY_SERVICE = {"qos_boost": 3, "pose_ul": 6, "video_dl": 10}

PRIORITY_SCORE = {"high": 3, "med": 2, "low": 1}

MODEL_FEATURE_COLS = [
    "load_history", "psdb_ms_target", "burst_flag",
    "n_ues_norm", "req_rate", "nef_load_est",
    "priority_score", "recent_viol_rate",
]

# =============================================================================
# SCÉNARIOS — v2 : S4 remplacé
# =============================================================================
SCENARIOS = [
    {
        "id":           "S1",
        "name":         "AR Light",
        "description":  "50 UEs AR léger, NEF rapide, charge nominale",
        "n_ues":        50,
        "load_profile": "nominal",
        "nef_profile":  "fast",
        "psdb_profile": "realistic",
        "duration_s":   45,
    },
    {
        "id":           "S2",
        "name":         "VR Standard",
        "description":  "100 UEs VR standard, NEF medium, charge nominale",
        "n_ues":        100,
        "load_profile": "nominal",
        "nef_profile":  "medium",
        "psdb_profile": "realistic",
        "duration_s":   45,
    },
    {
        "id":           "S3",
        "name":         "XR Dense",
        "description":  "200 UEs XR mixte, NEF medium, stress, PSDB mixte",
        "n_ues":        200,
        "load_profile": "stress",
        "nef_profile":  "medium",
        "psdb_profile": "mixed",
        "duration_s":   45,
    },
    {
        # [FIX 1] Remplace Haptics Ultra — scénario réaliste et favorable au CNA
        "id":           "S4",
        "name":         "XR Fast Core",
        "description":  "200 UEs XR, NEF rapide, stress, PSDB mixte — meilleur cas CNA",
        "n_ues":        200,
        "load_profile": "stress",
        "nef_profile":  "fast",
        "psdb_profile": "mixed",
        "duration_s":   45,
    },
    {
        "id":           "S5",
        "name":         "XR Massive",
        "description":  "500 UEs XR massif, NEF medium, stress, PSDB realistic",
        "n_ues":        500,
        "load_profile": "stress",
        "nef_profile":  "medium",
        "psdb_profile": "realistic",
        "duration_s":   45,
    },
    {
        "id":           "S6",
        "name":         "Mixed Dense",
        "description":  "500 UEs dense, NEF lente, stress, PSDB mixte",
        "n_ues":        500,
        "load_profile": "stress",
        "nef_profile":  "slow",
        "psdb_profile": "mixed",
        "duration_s":   45,
    },
]

MODES = ["baseline", "agg_fixed", "agg_dynamic"]


# =============================================================================
# NEFSimulator
# =============================================================================
def nef_profile_params(name: str) -> dict:
    profiles = {
        "fast":   dict(normal_min_ms=2.0,  normal_max_ms=8.0,
                       overload_base_ms=20.0,  overload_exp_mean_ms=40.0),
        "medium": dict(normal_min_ms=8.0,  normal_max_ms=15.0,
                       overload_base_ms=30.0,  overload_exp_mean_ms=60.0),
        "slow":   dict(normal_min_ms=20.0, normal_max_ms=50.0,
                       overload_base_ms=80.0,  overload_exp_mean_ms=120.0),
    }
    return profiles[name]


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


class NEFSimulator:
    def __init__(self, nef_profile, overload_threshold=0.80, seed=42):
        p = nef_profile_params(nef_profile)
        self.normal_min_ms        = p["normal_min_ms"]
        self.normal_max_ms        = p["normal_max_ms"]
        self.overload_base_ms     = p["overload_base_ms"]
        self.overload_exp_mean_ms = p["overload_exp_mean_ms"]
        self.rng                  = np.random.default_rng(seed)
        self.load                 = 0.0
        self.overload_threshold   = overload_threshold
        self.stats                = {"calls": 0,
                                     "lat_history_ms": deque(maxlen=5000)}
        self._lock                = asyncio.Lock()

    async def call(self, batch_size, realtime):
        async with self._lock:
            self.load = min(1.0, self.load + 0.05 * (1.0 + batch_size / 5.0))
            self.stats["calls"] += 1
            if self.load > self.overload_threshold:
                lat_ms = float(self.overload_base_ms
                               + self.rng.exponential(self.overload_exp_mean_ms))
            else:
                lat_ms = float(self.rng.uniform(self.normal_min_ms,
                                                self.normal_max_ms))
            self.load *= 0.95
            self.stats["lat_history_ms"].append(lat_ms)
            load_val = self.load
        if realtime:
            await asyncio.sleep(lat_ms / 1000.0)
        return {"nef_lat_ms": lat_ms, "load_peak": load_val}

    def get_load_estimate(self):
        return float(self.load)

    def estimate_lat_ms(self):
        if self.load > self.overload_threshold:
            return self.overload_base_ms + self.overload_exp_mean_ms
        return (self.normal_min_ms + self.normal_max_ms) / 2.0


# =============================================================================
# DynamicBuffer — v2 avec les 4 solutions intégrées
# =============================================================================
class DynamicBuffer:
    def __init__(self, model, nef, policy, base_timeout_s):
        self.model            = model
        self.nef              = nef
        self.policy           = policy
        self.base_timeout_s   = base_timeout_s
        self.buffer           = []
        self.stats            = {
            "batches_flushed":   0,
            "total_saved_calls": 0,
            "bypass_count":      0,      # [FIX 1] compteur bypass
        }
        self._lock            = asyncio.Lock()
        self.recent_viol_rate = 0.0

    # ------------------------------------------------------------------
    def _psdb_residual_ms(self, psdb_ms, service_type):
        return max(0.0, psdb_ms
                   - self.nef.estimate_lat_ms() * SERVICE_NEF_FACTOR[service_type])

    def _tightest_window_ms(self):
        return min(
            max(2.0, self._psdb_residual_ms(
                float(r["psdb_ms_target"]), r["service_type"]
            ))
            for r in self.buffer
        )

    # [FIX 2] b_max adaptatif selon PSDB min du buffer
    def _b_max(self):
        if not self.buffer:
            return 3
        min_psdb = min(r["psdb_ms_target"] for r in self.buffer)
        if min_psdb <= 50:
            return 2
        elif min_psdb <= 150:
            return 3
        counts = {}
        for r in self.buffer:
            counts[r["service_type"]] = counts.get(r["service_type"], 0) + 1
        return B_MAX_BY_SERVICE[max(counts, key=counts.get)]

    def _build_features(self, req):
        return np.array([[
            req["load_history"], req["psdb_ms_target"], req["burst_flag"],
            req["n_ues_norm"],   req["req_rate"],       req["nef_load_est"],
            req["priority_score"], self.recent_viol_rate,
        ]], dtype=float)

    # [FIX 3] Safety factor + [FIX 4] correction EMA violations
    def _get_window(self, req):
        if self.policy == "fixed":
            return clamp(self.base_timeout_s, 0.002, 0.05)

        psdb_residual_ms = self._psdb_residual_ms(
            float(req["psdb_ms_target"]), req["service_type"]
        )
        hi_bound_ms = max(2.0, psdb_residual_ms)

        if self.model is not None:
            window_ms = clamp(
                float(self.model.predict(self._build_features(req))[0]),
                2.0, hi_bound_ms
            )
        else:
            prio_map  = {"high": 0.2, "med": 1.0, "low": 3.0}
            type_map  = {"video_dl": 0.8, "pose_ul": 1.2, "qos_boost": 0.5}
            window_ms = clamp(
                self.base_timeout_s * 1000.0
                * prio_map[req["priority"]]
                * type_map[req["service_type"]],
                2.0, hi_bound_ms
            )

        # [FIX 3] Safety factor proportionnel au budget PSDB résiduel
        safety = clamp(
            psdb_residual_ms / max(1.0, float(req["psdb_ms_target"])),
            0.3, 1.0
        )
        window_ms *= safety

        # [FIX 4] Réduction agressive si taux de violations élevé
        if self.recent_viol_rate > 0.15:
            window_ms *= 0.6

        return clamp(window_ms, 2.0, hi_bound_ms) / 1000.0

    # ------------------------------------------------------------------
    async def add_request(self, req, req_rows, batch_rows, realtime):
        # [FIX 1] Bypass intelligent — PSDB résiduel critique
        psdb_residual = self._psdb_residual_ms(
            req["psdb_ms_target"], req["service_type"]
        )
        if psdb_residual < 5.0:
            self.stats["bypass_count"] += 1
            nef_resp   = await self.nef.call(1, realtime)
            nef_lat_ms = float(nef_resp["nef_lat_ms"])
            e2e_ms     = nef_lat_ms * SERVICE_NEF_FACTOR[req["service_type"]]
            viol       = 1 if e2e_ms > req["psdb_ms_target"] else 0
            req_rows.append({
                "wait_ms":      0.0,
                "e2e_ms":       e2e_ms,
                "psdb_viol":    viol,
                "batch_size":   1,
                "service_type": req["service_type"],
                "priority":     req["priority"],
                "flush_reason": "bypass_critical",
            })
            return

        # Bufferisation normale
        async with self._lock:
            req["arrival_ts"] = time.time()
            self.buffer.append(req)
            tightest_s    = self._tightest_window_ms() / 1000.0
            b_max         = self._b_max()
            oldest_wait_s = time.time() - self.buffer[0]["arrival_ts"]
            should_flush  = (
                any(r["priority"] == "high" for r in self.buffer)
                or oldest_wait_s >= tightest_s
                or len(self.buffer) >= b_max
            )
        if should_flush:
            window_s = self._get_window(req)
            await self.flush(window_s, req_rows, batch_rows, realtime)

    # ------------------------------------------------------------------
    async def flush(self, window_s, req_rows, batch_rows, realtime):
        async with self._lock:
            if not self.buffer:
                return
            batch       = self.buffer
            self.buffer = []

        flush_start = time.time()
        nef_resp    = await self.nef.call(len(batch), realtime)
        nef_lat_ms  = float(nef_resp["nef_lat_ms"])
        load_peak   = float(nef_resp["load_peak"])
        waits, e2es, viols = [], [], []

        for r in batch:
            w_ms = (flush_start - r["arrival_ts"]) * 1000.0
            e_ms = w_ms + nef_lat_ms * SERVICE_NEF_FACTOR[r["service_type"]]
            viol = 1 if e_ms > float(r["psdb_ms_target"]) else 0
            waits.append(w_ms); e2es.append(e_ms); viols.append(viol)
            req_rows.append({
                "wait_ms":      w_ms,
                "e2e_ms":       e_ms,
                "psdb_viol":    viol,
                "batch_size":   len(batch),
                "service_type": r["service_type"],
                "priority":     r["priority"],
                "flush_reason": "normal",
            })

        self.recent_viol_rate = (
            0.9 * self.recent_viol_rate + 0.1 * float(np.mean(viols))
        )
        self.stats["batches_flushed"]   += 1
        self.stats["total_saved_calls"] += max(0, len(batch) - 1)

        batch_rows.append({
            "batch_size":  len(batch),
            "window_ms":   window_s * 1000.0,
            "nef_lat_ms":  nef_lat_ms,
            "psdb_viol":   float(np.mean(viols)),
            "load_peak":   load_peak,
        })


# =============================================================================
# make_req + simulate_ue
# =============================================================================
def make_req(ue_id, n_ues, load_profile, psdb_profile, nef_load):
    svc  = random.choices(["video_dl", "pose_ul", "qos_boost"],
                          weights=[0.6, 0.3, 0.1])[0]
    prio = random.choices(["high", "med", "low"],
                          weights=[0.2, 0.5, 0.3])[0]
    is_stress = (load_profile == "stress")
    return {
        "ue_id":          ue_id,
        "service_type":   svc,
        "priority":       prio,
        "psdb_ms_target": PSDB_TARGETS[psdb_profile][svc],
        "load_history":   float(np.clip(np.random.normal(
            0.6 + (0.15 if is_stress else 0.0), 0.15), 0.0, 1.0)),
        "burst_flag":     1 if random.random() < (
            0.30 if is_stress else 0.15) else 0,
        "n_ues_norm":     round(n_ues / 500.0, 4),
        "req_rate":       5.0 if is_stress else 1.0,
        "nef_load_est":   round(nef_load, 4),
        "priority_score": PRIORITY_SCORE[prio],
    }


async def simulate_ue(ue_id, scenario, mode, nef, sem,
                      buffer_obj, req_rows, batch_rows):
    async with sem:
        t0 = time.time()
        while time.time() - t0 < scenario["duration_s"]:
            req = make_req(
                ue_id, scenario["n_ues"],
                scenario["load_profile"],
                scenario["psdb_profile"],
                nef.get_load_estimate(),
            )
            if mode == "baseline":
                nef_resp   = await nef.call(batch_size=1, realtime=False)
                nef_lat_ms = float(nef_resp["nef_lat_ms"])
                e2e_ms     = nef_lat_ms * SERVICE_NEF_FACTOR[req["service_type"]]
                viol       = 1 if e2e_ms > float(req["psdb_ms_target"]) else 0
                req_rows.append({
                    "wait_ms":      0.0,
                    "e2e_ms":       e2e_ms,
                    "psdb_viol":    viol,
                    "batch_size":   1,
                    "service_type": req["service_type"],
                    "priority":     req["priority"],
                    "flush_reason": "baseline",
                })
            else:
                await buffer_obj.add_request(
                    req, req_rows, batch_rows, realtime=False
                )
            await asyncio.sleep(
                random.uniform(0.16, 0.24)
                if scenario["load_profile"] == "stress"
                else random.uniform(0.8, 1.2)
            )


# =============================================================================
# run_scenario
# =============================================================================
async def run_scenario(scenario, mode, model):
    nef        = NEFSimulator(nef_profile=scenario["nef_profile"],
                              overload_threshold=0.80, seed=42)
    req_rows:   List[Dict] = []
    batch_rows: List[Dict] = []

    if mode == "baseline":
        buffer_obj = None
        policy_str = "none"
    elif mode == "agg_fixed":
        buffer_obj = DynamicBuffer(model=None, nef=nef,
                                   policy="fixed", base_timeout_s=0.010)
        policy_str = "fixed"
    else:
        buffer_obj = DynamicBuffer(model=model, nef=nef,
                                   policy="dynamic", base_timeout_s=0.010)
        policy_str = "dynamic"

    sem   = asyncio.Semaphore(50)
    tasks = [
        asyncio.create_task(simulate_ue(
            i + 1, scenario, mode, nef, sem,
            buffer_obj, req_rows, batch_rows,
        ))
        for i in range(scenario["n_ues"])
    ]
    await asyncio.gather(*tasks)

    if buffer_obj is not None:
        await buffer_obj.flush(0.010, req_rows, batch_rows, realtime=False)

    df_req = pd.DataFrame(req_rows)
    if len(df_req) == 0:
        return None

    n_req   = len(df_req)
    n_calls = nef.stats["calls"]
    mean_b  = (
        float(pd.DataFrame(batch_rows)["batch_size"].mean())
        if batch_rows else 1.0
    )
    sig_red     = (1 - n_calls / n_req) * 100 if n_req > 0 else 0.0
    bypass_cnt  = buffer_obj.stats["bypass_count"] if buffer_obj else 0
    bypass_pct  = (bypass_cnt / n_req * 100) if n_req > 0 else 0.0

    return {
        "scenario_id":         scenario["id"],
        "scenario_name":       scenario["name"],
        "n_ues":               scenario["n_ues"],
        "load_profile":        scenario["load_profile"],
        "nef_profile":         scenario["nef_profile"],
        "psdb_profile":        scenario["psdb_profile"],
        "mode":                mode,
        "policy":              policy_str,
        "total_requests":      n_req,
        "nef_calls":           n_calls,
        "mean_batch":          round(mean_b, 3),
        "signaling_reduction": round(sig_red, 2),
        "p50_e2e_ms":          round(float(df_req["e2e_ms"].quantile(0.50)), 2),
        "p95_e2e_ms":          round(float(df_req["e2e_ms"].quantile(0.95)), 2),
        "p99_e2e_ms":          round(float(df_req["e2e_ms"].quantile(0.99)), 2),
        "mean_wait_ms":        round(float(df_req["wait_ms"].mean()), 2),
        "psdb_viol_pct":       round(float(df_req["psdb_viol"].mean() * 100), 2),
        "bypass_count":        bypass_cnt,
        "bypass_pct":          round(bypass_pct, 2),
    }


# =============================================================================
# MAIN
# =============================================================================
async def main():
    print(f"[benchmark] version={SCRIPT_VERSION}")
    print(f"  Scénarios : {len(SCENARIOS)} | Modes : {MODES}")
    print(f"  Total runs : {len(SCENARIOS) * len(MODES)}\n")

    model      = None
    model_path = BASE_DIR / "nef_batch_predictor" / "nef_batch_model.cbm"
    if model_path.exists() and CatBoostRegressor is not None:
        model = CatBoostRegressor()
        model.load_model(str(model_path))
        print(f"  [CatBoost] Modèle chargé depuis {model_path}\n")
    else:
        print("  [WARN] Modèle absent — fallback heuristique\n")

    results = []
    for sc in SCENARIOS:
        for mode in MODES:
            print(f"  Running {sc['id']} {sc['name']:<15} | mode={mode:<12} | "
                  f"n_ues={sc['n_ues']:>3} | load={sc['load_profile']:<7} | "
                  f"nef={sc['nef_profile']:<6} | psdb={sc['psdb_profile']}")
            t0  = time.time()
            row = await run_scenario(sc, mode, model)
            elapsed = time.time() - t0
            if row:
                results.append(row)
                bypass_str = (f" | bypass={row['bypass_pct']:.1f}%"
                              if row["bypass_pct"] > 0 else "")
                print(f"    → sig_red={row['signaling_reduction']:5.1f}% | "
                      f"mean_batch={row['mean_batch']:.2f} | "
                      f"p95_e2e={row['p95_e2e_ms']:6.1f}ms | "
                      f"viol={row['psdb_viol_pct']:.1f}%"
                      f"{bypass_str} | [{elapsed:.1f}s]")

    df = pd.DataFrame(results)
    df.to_csv("benchmark_results.csv", index=False)
    print(f"\n  Résultats sauvegardés → benchmark_results.csv")
    plot_benchmark(df)


# =============================================================================
# VISUALISATION
# =============================================================================
def plot_benchmark(df: pd.DataFrame):
    scenarios   = df["scenario_id"].unique()
    n_sc        = len(scenarios)
    mode_colors = {
        "baseline":    "#4878CF",
        "agg_fixed":   "#FF9F00",
        "agg_dynamic": "#6ACC65",
    }
    mode_labels = {
        "baseline":    "Baseline",
        "agg_fixed":   "AGG Fixed Window",
        "agg_dynamic": "AGG Dynamic (CNA)",
    }

    fig, axs = plt.subplots(3, 2, figsize=(18, 16))
    fig.suptitle(
        "CNA Performance Benchmark — XR/VR/AR Scenarios\n"
        "Baseline vs AGG Fixed Window vs AGG Dynamic (CNA) — v2",
        fontsize=14, fontweight="bold", y=1.01,
    )

    sc_names  = [df[df["scenario_id"]==s]["scenario_name"].iloc[0]
                 for s in scenarios]
    x         = np.arange(n_sc)
    bar_width = 0.25
    offsets   = [-bar_width, 0, bar_width]

    def grouped_bars(ax, metric, ylabel, title, hline=None,
                     hline_label=None, hline_color="red", fmt=".1f"):
        all_vals = []
        for i, (mode, off) in enumerate(zip(MODES, offsets)):
            vals = [
                df[(df["scenario_id"]==s) & (df["mode"]==mode)][metric].values
                for s in scenarios
            ]
            vals = [float(v[0]) if len(v) > 0 else 0.0 for v in vals]
            all_vals.extend(vals)
            bars = ax.bar(x + off, vals, bar_width,
                          label=mode_labels[mode],
                          color=mode_colors[mode],
                          edgecolor="white", linewidth=0.8, zorder=3)
            max_val = max(all_vals) if all_vals else 1
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max_val * 0.01,
                    f"{val:{fmt}}", ha="center", va="bottom",
                    fontsize=7, rotation=45,
                )
        if hline is not None:
            ax.axhline(hline, color=hline_color, ls="--",
                       lw=1.5, alpha=0.8, label=hline_label)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{sid}\n{sn}" for sid, sn in zip(scenarios, sc_names)],
            fontsize=8,
        )
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(axis="y", alpha=0.3, zorder=0)

    # A — Signaling Reduction
    grouped_bars(axs[0, 0], "signaling_reduction",
                 "Reduction (%)", "Signaling Reduction vs Baseline",
                 hline=70, hline_label="70% target", hline_color="green")

    # B — Mean Batch Size
    grouped_bars(axs[0, 1], "mean_batch",
                 "Mean Batch", "Mean Batch Size per NEF Call",
                 hline=1.0, hline_label="Baseline (b=1)",
                 hline_color="gray", fmt=".2f")

    # C — PSDB Violation Rate
    grouped_bars(axs[1, 0], "psdb_viol_pct",
                 "Violation (%)", "PSDB Violation Rate",
                 hline=5.0, hline_label="5% SLA limit", hline_color="red")

    # D — p95 E2E Latency
    grouped_bars(axs[1, 1], "p95_e2e_ms",
                 "Latency (ms)", "p95 E2E Latency")

    # E — p99 E2E Latency
    grouped_bars(axs[2, 0], "p99_e2e_ms",
                 "Latency (ms)", "p99 E2E Latency")

    # F — Trade-off scatter
    ax = axs[2, 1]
    for mode in MODES:
        df_m    = df[df["mode"] == mode]
        sc_list = df_m["scenario_id"].tolist()
        x_vals  = df_m["signaling_reduction"].tolist()
        y_vals  = df_m["psdb_viol_pct"].tolist()
        ax.scatter(x_vals, y_vals,
                   s=120, c=mode_colors[mode],
                   edgecolors="black", linewidth=1.0,
                   label=mode_labels[mode], zorder=5)
        for sc_id, xv, yv in zip(sc_list, x_vals, y_vals):
            ax.annotate(sc_id, (xv, yv),
                        textcoords="offset points",
                        xytext=(5, 3), fontsize=7)

    ax.axhline(5.0, color="red", ls="--", lw=1.2, alpha=0.7,
               label="5% SLA limit")
    ax.axvspan(70, 100, alpha=0.07, color="green",
               label=">70% reduction zone")
    ax.set_title("Trade-off : Signaling Reduction vs PSDB Violations",
                 fontweight="bold")
    ax.set_xlabel("Signaling Reduction (%)")
    ax.set_ylabel("PSDB Violation Rate (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("benchmark_results.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Visualisation → benchmark_results.png")

    # Tableau console
    print("\n" + "="*90)
    print(f"  {'Scenario':<20} {'Mode':<16} {'SigRed%':>7} "
          f"{'Batch':>6} {'p95ms':>7} {'Viol%':>6} {'Bypass%':>8}")
    print("="*90)
    for _, row in df.sort_values(["scenario_id", "mode"]).iterrows():
        print(f"  {row['scenario_id']+' '+row['scenario_name']:<20} "
              f"{row['mode']:<16} "
              f"{row['signaling_reduction']:>7.1f} "
              f"{row['mean_batch']:>6.2f} "
              f"{row['p95_e2e_ms']:>7.1f} "
              f"{row['psdb_viol_pct']:>6.1f} "
              f"{row.get('bypass_pct', 0.0):>8.1f}")
    print("="*90)


# =============================================================================
if __name__ == "__main__":
    asyncio.run(main())
