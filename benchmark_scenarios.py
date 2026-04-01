
import asyncio
import time
import random
from pathlib import Path
from collections import deque
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

try:
    import joblib
    JOBLIB_OK = True
except ImportError:
    JOBLIB_OK = False



# =============================================================================
# FONT CONFIG — lisibilité
# =============================================================================
FONT_CFG = {
    "font.size":        13,
    "axes.titlesize":   15,
    "axes.labelsize":   13,
    "xtick.labelsize":  12,
    "ytick.labelsize":  12,
    "legend.fontsize":  12,
    "figure.titlesize": 16,
}

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR       = Path("C:/Users/skhalil_37365/Documents/NEF AGG 3")
SCRIPT_VERSION = "2026-03-03_vFinale+donuts"

PSDB_TARGETS = {
    "strict":    {"video_dl": 50,  "pose_ul": 20,  "qos_boost": 10},
    "realistic": {"video_dl": 300, "pose_ul": 200, "qos_boost": 150},
    "mixed":     {"video_dl": 300, "pose_ul": 200, "qos_boost": 10},
}
SERVICE_NEF_FACTOR = {"video_dl": 1.0, "pose_ul": 0.6, "qos_boost": 0.2}
PRIORITY_SCORE     = {"high": 3, "med": 2, "low": 1}
MODEL_FEATURE_COLS = [
    "load_history", "psdb_ms_target", "burst_flag",
    "n_ues_norm", "req_rate", "nef_load_est",
    "priority_score", "recent_viol_rate",
]

# =============================================================================
# SCÉNARIOS
# =============================================================================
SCENARIOS = [
    {"id": "S1", "name": "AR Light",
     "n_ues": 50,  "load_profile": "nominal", "nef_profile": "fast",
     "psdb_profile": "realistic", "duration_s": 45},
    {"id": "S2", "name": "VR Standard",
     "n_ues": 100, "load_profile": "nominal", "nef_profile": "medium",
     "psdb_profile": "realistic", "duration_s": 45},
    {"id": "S3", "name": "XR Dense",
     "n_ues": 200, "load_profile": "stress",  "nef_profile": "medium",
     "psdb_profile": "mixed",     "duration_s": 45},
    {"id": "S4", "name": "XR Fast Core",
     "n_ues": 200, "load_profile": "stress",  "nef_profile": "fast",
     "psdb_profile": "mixed",     "duration_s": 45},
    {"id": "S5", "name": "XR Massive",
     "n_ues": 500, "load_profile": "stress",  "nef_profile": "medium",
     "psdb_profile": "realistic", "duration_s": 45},
    {"id": "S6", "name": "Mixed Dense",
     "n_ues": 500, "load_profile": "stress",  "nef_profile": "slow",
     "psdb_profile": "mixed",     "duration_s": 45},
]
MODES = ["baseline", "agg_fixed", "agg_dynamic"]


# ── Ajout ici ────────────────────────────────────────────────────────────────
mode_colors = {
    "baseline":    "#4878CF",
    "agg_fixed":   "#FF9F00",
    "agg_dynamic": "#6ACC65",
}
mode_labels = {
    "baseline":    "Baseline",
    "agg_fixed":   "AGG Fixed-PIE (RFC 8033)",
    "agg_dynamic": "AGG Dynamic CANEFA★",
}

# =============================================================================
# NEFSimulator
# =============================================================================
def nef_profile_params(name):
    return {
        "fast":   dict(normal_min_ms=2.0,  normal_max_ms=8.0,
                       overload_base_ms=20.0,  overload_exp_mean_ms=40.0,
                       overload_threshold=0.80),
        "medium": dict(normal_min_ms=8.0,  normal_max_ms=15.0,
                       overload_base_ms=30.0,  overload_exp_mean_ms=60.0,
                       overload_threshold=0.80),
        "slow":   dict(normal_min_ms=20.0, normal_max_ms=50.0,
                       overload_base_ms=80.0,  overload_exp_mean_ms=120.0,
                       overload_threshold=0.75),
    }[name]


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


class NEFSimulator:
    def __init__(self, nef_profile, seed=42):
        p = nef_profile_params(nef_profile)
        self.normal_min_ms        = p["normal_min_ms"]
        self.normal_max_ms        = p["normal_max_ms"]
        self.overload_base_ms     = p["overload_base_ms"]
        self.overload_exp_mean_ms = p["overload_exp_mean_ms"]
        self.overload_threshold   = p["overload_threshold"]
        self.rng                  = np.random.default_rng(seed)
        self.load                 = 0.0
        self.stats                = {"calls": 0, "lat_history_ms": deque(maxlen=5000)}
        self._lock                = asyncio.Lock()

    async def call(self, batch_size, realtime):
        async with self._lock:
            self.load = min(1.0, self.load + 0.05 * (1.0 + batch_size / 5.0))
            self.stats["calls"] += 1
            if self.load > self.overload_threshold:
                lat_ms = float(self.overload_base_ms
                               + self.rng.exponential(self.overload_exp_mean_ms))
            else:
                lat_ms = float(self.rng.uniform(self.normal_min_ms, self.normal_max_ms))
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
# PIEWindowController — RFC 8033
# =============================================================================
class PIEWindowController:
    QDELAY_REF_MS = 15.0
    ALPHA         = 0.125
    BETA          = 1.25
    T_UPDATE_S    = 0.030
    WINDOW_MIN_MS = 2.0
    WINDOW_MAX_MS = 50.0

    def __init__(self, init_window_ms=15.0):
        self.window_ms    = init_window_ms
        self.qdelay_old   = 0.0
        self._last_update = time.time()

    def update(self, current_qdelay_ms):
        now = time.time()
        if (now - self._last_update) < self.T_UPDATE_S:
            return self.window_ms
        err            = current_qdelay_ms - self.QDELAY_REF_MS
        err_diff       = current_qdelay_ms - self.qdelay_old
        delta          = self.ALPHA * err + self.BETA * err_diff
        self.window_ms = clamp(self.window_ms - delta,
                               self.WINDOW_MIN_MS, self.WINDOW_MAX_MS)
        self.qdelay_old   = current_qdelay_ms
        self._last_update = now
        return self.window_ms

    def get_window_s(self):
        return self.window_ms / 1000.0


# =============================================================================
# DynamicBuffer — vFinale+donuts
# =============================================================================
class DynamicBuffer:
    # [F4] Bypass threshold adaptatif par service
    BYPASS_THRESHOLD_BY_SERVICE = {
        "qos_boost": 4.0,
        "pose_ul":   8.0,
        "video_dl":  12.0,
    }
    # [F5] Fenêtre max conservative
    HI_BOUND_RATIO = 0.75

    def __init__(self, model, nef, policy, base_timeout_s, bias_correction_ms=0.0, service_nef_factor=None):
        self.service_nef_factor = service_nef_factor or SERVICE_NEF_FACTOR
        self.model              = model
        self.nef                = nef
        self.policy             = policy
        self.base_timeout_s     = base_timeout_s
        self.bias_correction_ms = bias_correction_ms
        self.buffer: List[Dict] = []
        self.stats = {
            "batches_flushed":   0,
            "total_saved_calls": 0,
            "bypass_count":      0,
            "bypass_viol_count": 0,
        }
        self._lock            = asyncio.Lock()
        self.recent_viol_rate = 0.0
        self.pie = PIEWindowController(
            init_window_ms=base_timeout_s * 1000.0
        ) if policy == "fixed" else None

    def _psdb_residual_ms(self, psdb_ms, service_type):
        return max(0.0, psdb_ms - self.nef.estimate_lat_ms() * self.service_nef_factor[service_type])  # ← self.

    def _b_max(self):
        if not self.buffer:
            return 4
        min_psdb = min(r["psdb_ms_target"] for r in self.buffer)
        if   min_psdb <= 20:  return 2
        elif min_psdb <= 50:  return 4
        elif min_psdb <= 150: return 6
        else:
            counts = {}
            for r in self.buffer:
                counts[r["service_type"]] = counts.get(r["service_type"], 0) + 1
            dominant = max(counts, key=counts.get)
            return {"qos_boost": 4, "pose_ul": 6, "video_dl": 10}[dominant]

    def _build_features(self, req):
        return np.array([[
            req["load_history"], req["psdb_ms_target"], req["burst_flag"],
            req["n_ues_norm"],   req["req_rate"],       req["nef_load_est"],
            req["priority_score"], self.recent_viol_rate,
        ]], dtype=float)

    def _get_window(self, req) -> float:
        psdb_residual_ms = self._psdb_residual_ms(
            float(req["psdb_ms_target"]), req["service_type"])
        hi_bound_ms = max(2.0, min(psdb_residual_ms * self.HI_BOUND_RATIO, 160.0))

        if self.policy == "fixed":
            if self.buffer:
                oldest_wait_ms = (time.time() - self.buffer[0]["arrival_ts"]) * 1000.0
                self.pie.update(oldest_wait_ms)
            window_ms = clamp(self.pie.window_ms, 2.0, hi_bound_ms)
        else:
            if self.model is not None:
                raw_pred  = float(self.model.predict(self._build_features(req))[0])
                window_ms = float(np.clip(raw_pred * psdb_residual_ms,
                                          2.0, hi_bound_ms))
                window_ms = max(2.0, window_ms - self.bias_correction_ms)
            else:
                prio_frac = {3: 0.15, 2: 0.45, 1: 0.70}[req["priority_score"]]
                window_ms = float(np.clip(prio_frac * psdb_residual_ms,
                                          2.0, hi_bound_ms))

            if self.recent_viol_rate > 0.20:
                window_ms *= max(0.70, 1.0 - self.recent_viol_rate)

            window_ms = clamp(window_ms, 2.0, hi_bound_ms)

        return window_ms / 1000.0

    async def add_request(self, req, req_rows, batch_rows, realtime):
        psdb_residual    = self._psdb_residual_ms(
            req["psdb_ms_target"], req["service_type"])
        bypass_threshold = self.BYPASS_THRESHOLD_BY_SERVICE.get(
            req["service_type"], 10.0)

        if psdb_residual < bypass_threshold:
            self.stats["bypass_count"] += 1
            nef_resp   = await self.nef.call(1, realtime)
            nef_lat_ms = float(nef_resp["nef_lat_ms"])
            e2e_ms     = nef_lat_ms * SERVICE_NEF_FACTOR[req["service_type"]]
            viol       = 1 if e2e_ms > req["psdb_ms_target"] else 0
            if viol:
                self.stats["bypass_viol_count"] += 1
            req_rows.append({
                "wait_ms": 0.0, "e2e_ms": e2e_ms, "psdb_viol": viol,
                "batch_size": 1, "service_type": req["service_type"],
                "priority": req["priority"], "flush_reason": "bypass_critical",
            })
            return

        async with self._lock:
            req["arrival_ts"] = time.time()
            self.buffer.append(req)
            window_s      = self._get_window(req)
            oldest_wait_s = time.time() - self.buffer[0]["arrival_ts"]
            b_max         = self._b_max()
            should_flush  = (oldest_wait_s >= window_s or len(self.buffer) >= b_max)

        if should_flush:
            await self.flush(window_s, req_rows, batch_rows, realtime)

    async def flush(self, window_s, req_rows, batch_rows, realtime):
        async with self._lock:
            if not self.buffer:
                return
            now   = time.time()
            ready = [r for r in self.buffer
                     if r.get("priority") == "high"
                     or (now - r["arrival_ts"]) * 1000.0 >= window_s * 1000.0 * 0.8]
            if not ready:
                ready = self.buffer[:]
            ready.sort(key=lambda r: (0 if r.get("priority") == "high" else 1))
            self.buffer = [r for r in self.buffer if r not in ready]
            batch = ready

        if not batch:
            return

        flush_start = time.time()
        nef_resp    = await self.nef.call(len(batch), realtime)
        nef_lat_ms  = float(nef_resp["nef_lat_ms"])
        load_peak   = float(nef_resp["load_peak"])
        viols       = []

        for r in batch:
            w_ms = (flush_start - r["arrival_ts"]) * 1000.0
            e_ms = w_ms + nef_lat_ms * SERVICE_NEF_FACTOR[r["service_type"]]
            viol = 1 if e_ms > float(r["psdb_ms_target"]) else 0
            viols.append(viol)
            req_rows.append({
                "wait_ms": w_ms, "e2e_ms": e_ms, "psdb_viol": viol,
                "batch_size": len(batch), "service_type": r["service_type"],
                "priority": r["priority"], "flush_reason": "normal",
            })

        self.recent_viol_rate = (
            0.9 * self.recent_viol_rate + 0.1 * float(np.mean(viols))
        )
        self.stats["batches_flushed"]   += 1
        self.stats["total_saved_calls"] += max(0, len(batch) - 1)
        batch_rows.append({
            "batch_size": len(batch),
            "window_ms":  window_s * 1000.0,
            "nef_lat_ms": nef_lat_ms,
            "psdb_viol":  float(np.mean(viols)),
            "load_peak":  load_peak,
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
        "burst_flag":     int(random.random() < (0.30 if is_stress else 0.15)),
        "n_ues_norm":     round(n_ues / 500.0, 4),
        "req_rate":       5.0 if is_stress else 1.0,
        "nef_load_est":   round(nef_load, 4),
        "priority_score": PRIORITY_SCORE[prio],
    }


async def simulate_ue(ue_id, scenario, mode, nef, sem, buffer_obj, req_rows, batch_rows, service_nef_factor=None):
    snf = service_nef_factor or SERVICE_NEF_FACTOR
    async with sem:
        t0 = time.time()
        while time.time() - t0 < scenario["duration_s"]:
            req = make_req(ue_id, scenario["n_ues"],
                           scenario["load_profile"], scenario["psdb_profile"],
                           nef.get_load_estimate())
            if mode == "baseline":
                nef_resp   = await nef.call(batch_size=1, realtime=False)
                nef_lat_ms = float(nef_resp["nef_lat_ms"])
                e2e_ms     = nef_lat_ms * SERVICE_NEF_FACTOR[req["service_type"]]
                viol       = 1 if e2e_ms > float(req["psdb_ms_target"]) else 0
                req_rows.append({
                    "wait_ms": 0.0, "e2e_ms": e2e_ms, "psdb_viol": viol,
                    "batch_size": 1, "service_type": req["service_type"],
                    "priority": req["priority"], "flush_reason": "baseline",
                })
            else:
                await buffer_obj.add_request(req, req_rows, batch_rows, realtime=False)
            await asyncio.sleep(
                random.uniform(0.16, 0.24) if scenario["load_profile"] == "stress"
                else random.uniform(0.8, 1.2)
            )


# =============================================================================
# run_scenario
# =============================================================================
async def run_scenario(scenario, mode, model, bias_correction_ms=0.0,  service_nef_factor=None):
    snf = service_nef_factor or SERVICE_NEF_FACTOR
    nef         = NEFSimulator(nef_profile=scenario["nef_profile"], seed=42)
    req_rows:   List[Dict] = []
    batch_rows: List[Dict] = []

    if mode == "baseline":
        buffer_obj = None
        policy_str = "none"
    elif mode == "agg_fixed":
        buffer_obj = DynamicBuffer(model=None, nef=nef, policy="fixed",
                                   base_timeout_s=0.015, service_nef_factor=snf)
        policy_str = "fixed_pie"
    else:
        buffer_obj = DynamicBuffer(model=model, nef=nef, policy="dynamic",
                                   base_timeout_s=0.015,
                                   bias_correction_ms=bias_correction_ms, service_nef_factor=snf)
        policy_str = "dynamic_ml"

    sem   = asyncio.Semaphore(50)
    tasks = [asyncio.create_task(simulate_ue(
        i + 1, scenario, mode, nef, sem, buffer_obj, req_rows, batch_rows, snf
    )) for i in range(scenario["n_ues"])]
    await asyncio.gather(*tasks)

    if buffer_obj is not None:
        await buffer_obj.flush(0.015, req_rows, batch_rows, realtime=False)

    df_req = pd.DataFrame(req_rows)
    if len(df_req) == 0:
        return None

    n_req        = len(df_req)
    n_calls      = nef.stats["calls"]
    mean_b       = float(pd.DataFrame(batch_rows)["batch_size"].mean()) if batch_rows else 1.0
    sig_red      = (1 - n_calls / n_req) * 100 if n_req > 0 else 0.0
    bypass_cnt   = buffer_obj.stats["bypass_count"]      if buffer_obj else 0
    bypass_v_cnt = buffer_obj.stats["bypass_viol_count"] if buffer_obj else 0
    bypass_pct   = (bypass_cnt   / n_req * 100)          if n_req > 0 else 0.0
    bypass_v_pct = (bypass_v_cnt / max(1, bypass_cnt) * 100) if bypass_cnt > 0 else 0.0

    df_buf = df_req[df_req["flush_reason"] != "bypass_critical"]
    df_byp = df_req[df_req["flush_reason"] == "bypass_critical"]
    viol_buf = float(df_buf["psdb_viol"].mean() * 100) if len(df_buf) > 0 else 0.0
    viol_byp = float(df_byp["psdb_viol"].mean() * 100) if len(df_byp) > 0 else 0.0

    pie_final = float(buffer_obj.pie.window_ms) if (buffer_obj and buffer_obj.pie) else 0.0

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
        "viol_buffered_pct":   round(viol_buf, 2),
        "viol_bypass_pct":     round(viol_byp, 2),
        "bypass_count":        bypass_cnt,
        "bypass_pct":          round(bypass_pct, 2),
        "pie_window_final_ms": round(pie_final, 2),
    }


# =============================================================================
# MAIN
# =============================================================================
async def main():
    print(f"[benchmark] version={SCRIPT_VERSION}")

    model           = None
    bias_correction = 0.0
    model_path    = BASE_DIR / "nef_batch_predictor" / "nef_batch_model.cbm"
    metadata_path = BASE_DIR / "nef_batch_predictor" / "metadata.joblib"

    print(f"\n  Modèle  : {model_path}")
    print(f"  Exists  : {model_path.exists()}")

    if model_path.exists() and CatBoostRegressor is not None:
        model = CatBoostRegressor()
        model.load_model(str(model_path))
        print(f"   Modèle CatBoost chargé")
        if JOBLIB_OK and metadata_path.exists():
            meta            = joblib.load(str(metadata_path))
            bias_correction = float(meta.get("bias_mean_ms", 0.0))
            target_col      = meta.get("target_col", "?")
            print(f"  Target modèle    : {target_col}")
            print(f"  Biais correction : {bias_correction:+.3f} ms")
            if target_col != "optimal_fraction":
                print(f"    ATTENTION : target={target_col} ≠ optimal_fraction")
    else:
        print(f"   Modèle absent — fallback heuristique fraction activé")

    print(f"\n  Biais correction : {bias_correction:+.3f} ms\n")

    results = []
    for sc in SCENARIOS:
        for mode in MODES:
            print(f"  {sc['id']} {sc['name']:<15} | {mode:<12} | "
                  f"n_ues={sc['n_ues']:>3} | nef={sc['nef_profile']:<6} | "
                  f"psdb={sc['psdb_profile']}")
            t0  = time.time()
            row = await run_scenario(sc, mode, model, bias_correction)
            dt  = time.time() - t0
            if row:
                results.append(row)
                pie_str    = f" | PIE={row['pie_window_final_ms']:.1f}ms" if row["pie_window_final_ms"] > 0 else ""
                bypass_str = f" | byp={row['bypass_pct']:.1f}%"          if row["bypass_pct"] > 0 else ""
                print(f"    → sig={row['signaling_reduction']:5.1f}% | "
                      f"batch={row['mean_batch']:.2f} | "
                      f"p95={row['p95_e2e_ms']:6.1f}ms | "
                      f"viol={row['psdb_viol_pct']:.1f}%"
                      f"{pie_str}{bypass_str} | [{dt:.1f}s]")

    df = pd.DataFrame(results)
    df.to_csv("benchmark_results.csv", index=False)
    print(f"\n  CSV → benchmark_results.csv")

    plot_benchmark(df)
    plot_violation_donuts(df)



# =============================================================================
# HELPER commun — barres groupées
# =============================================================================
def _grouped_bars(ax, df, scenarios, sc_names, metric, fmt,
                  annotate_bypass=False, annotate_pie=False):
    x         = np.arange(len(scenarios))
    bar_width = 0.25
    offsets   = [-bar_width, 0, bar_width]
    all_vals  = []
    bar_data  = {}

    for mode, off in zip(MODES, offsets):
        vals = []
        for s in scenarios:
            sub = df[(df["scenario_id"] == s) & (df["mode"] == mode)]
            vals.append(float(sub[metric].values[0]) if len(sub) > 0 else 0.0)
        all_vals.extend(vals)
        bar_data[mode] = (vals, off)

    max_val = max(all_vals) if all_vals else 1.0

    for mode, (vals, off) in bar_data.items():
        bars = ax.bar(x + off, vals, bar_width,
                      label=mode_labels[mode],
                      color=mode_colors[mode],
                      edgecolor="white", linewidth=0.8, zorder=3)

        for j, (bar, val) in enumerate(zip(bars, vals)):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max_val * 0.015,
                    f"{val:{fmt}}",
                    ha="center", va="bottom",
                    fontsize=11, fontweight="bold")

            if annotate_bypass and mode == "agg_dynamic":
                sc_id = scenarios[j]
                r = df[(df["scenario_id"] == sc_id) & (df["mode"] == "agg_dynamic")]
                if len(r) > 0:
                    byp = float(r["bypass_pct"].values[0])
                    if byp > 0.5 and bar.get_height() > max_val * 0.05:
                        ax.text(bar.get_x() + bar.get_width() / 2,
                                bar.get_height() * 0.45,
                                f"↑{byp:.0f}%\nbypass",
                                ha="center", va="center",
                                fontsize=9, color="white", fontweight="bold")

            if annotate_pie and mode == "agg_fixed":
                sc_id = scenarios[j]
                r = df[(df["scenario_id"] == sc_id) & (df["mode"] == "agg_fixed")]
                if len(r) > 0:
                    pw = float(r["pie_window_final_ms"].values[0])
                    if pw > 0 and bar.get_height() > max_val * 0.05:
                        ax.text(bar.get_x() + bar.get_width() / 2,
                                bar.get_height() * 0.45,
                                f"W={pw:.0f}ms",
                                ha="center", va="center",
                                fontsize=9, color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{sid}\n{sn}" for sid, sn in zip(scenarios, sc_names)],
        fontsize=12
    )
    ax.set_ylim(0, max_val * 1.20)
    ax.legend(fontsize=12, loc="upper left", framealpha=0.9)
    ax.grid(axis="y", alpha=0.35, zorder=0)


# =============================================================================
# VISUALISATION 1 — 6 figures séparées
# =============================================================================
def plot_benchmark(df):
    plt.rcParams.update(FONT_CFG)

    scenarios = list(df["scenario_id"].unique())
    sc_names  = [df[df["scenario_id"] == s]["scenario_name"].iloc[0]
                 for s in scenarios]

    METRICS = [
        ("signaling_reduction", "Reduction (%)",   "① Signaling Reduction per Scenario",  ".1f",  False, False, "fig1_signaling_reduction.png"),
        ("mean_batch",          "Mean Batch Size",  "② Mean Batch Size per Scenario",      ".2f",  False, False, "fig2_mean_batch.png"),
        ("psdb_viol_pct",       "Violation (%)",    "③ PSDB Violation Rate per Scenario",  ".1f",  True,  True,  "fig3_psdb_violations.png"),
        ("p95_e2e_ms",          "Latency (ms)",     "④ p95 E2E Latency per Scenario",      ".1f",  False, False, "fig4_p95_latency.png"),
        ("p99_e2e_ms",          "Latency (ms)",     "⑤ p99 E2E Latency per Scenario",      ".1f",  False, False, "fig5_p99_latency.png"),
    ]

    for metric, ylabel, title, fmt, ann_bypass, ann_pie, fname in METRICS:
        fig, ax = plt.subplots(figsize=(13, 7))
        fig.suptitle(title, fontsize=16, fontweight="bold")
        _grouped_bars(ax, df, scenarios, sc_names, metric, fmt,
                      annotate_bypass=ann_bypass, annotate_pie=ann_pie)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Scenario")
        plt.tight_layout()
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  PNG → {fname}")

    # ── Figure 6 : Trade-off scatter ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 8))
    fig.suptitle("⑥ Trade-off: Signaling Reduction vs PSDB Violations",
                 fontsize=16, fontweight="bold")
    markers = {"baseline": "o", "agg_fixed": "s", "agg_dynamic": "*"}
    for mode in MODES:
        df_m = df[df["mode"] == mode]
        ax.scatter(df_m["signaling_reduction"], df_m["psdb_viol_pct"],
                   s=200, c=mode_colors[mode], marker=markers[mode],
                   edgecolors="black", linewidth=1.0,
                   label=mode_labels[mode], zorder=5)
        for _, row in df_m.iterrows():
            ax.annotate(row["scenario_id"],
                        (row["signaling_reduction"], row["psdb_viol_pct"]),
                        textcoords="offset points", xytext=(8, 4),
                        fontsize=11, fontweight="bold")
    ax.set_xlabel("Signaling Reduction (%)")
    ax.set_ylabel("PSDB Violation Rate (%)")
    ax.legend(fontsize=12, framealpha=0.9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig6_tradeoff.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  PNG → fig6_tradeoff.png")

    # ── Console table ────────────────────────────────────────────────────────
    print("\n" + "=" * 120)
    print(f"  {'Scenario':<20} {'Mode':<16} {'SigRed%':>7} {'Batch':>6} "
          f"{'p95ms':>7} {'Viol%':>6} {'Viol_buf':>9} {'Viol_byp':>9} "
          f"{'Bypass%':>8} {'PIE_win':>8}")
    print("=" * 120)
    for _, row in df.sort_values(["scenario_id", "mode"]).iterrows():
        print(f"  {row['scenario_id']+' '+row['scenario_name']:<20} {row['mode']:<16} "
              f"{row['signaling_reduction']:>7.1f} {row['mean_batch']:>6.2f} "
              f"{row['p95_e2e_ms']:>7.1f} {row['psdb_viol_pct']:>6.1f} "
              f"{row.get('viol_buffered_pct', 0.0):>9.1f} "
              f"{row.get('viol_bypass_pct',   0.0):>9.1f} "
              f"{row.get('bypass_pct',        0.0):>8.1f} "
              f"{row.get('pie_window_final_ms',0.0):>8.1f}")
    print("=" * 120)


# =============================================================================
# VISUALISATION 2 — [F6] Donuts source violations CNA
# =============================================================================
# =============================================================================
# VISUALISATION 2 — Tableau récapitulatif violations CNA (remplace les donuts)
# =============================================================================
def plot_violation_donuts(df):
    plt.rcParams.update(FONT_CFG)

    COLORS = {
        "no_viol":       "#4CAF50",
        "viol_bypass":   "#E53935",
        "viol_buffered": "#FF9800",
        "header":        "#2C3E50",
        "row_even":      "#F8F9FA",
        "row_odd":       "#FFFFFF",
        "driver_ok":     "#E8F5E9",
        "driver_bypass": "#FFEBEE",
        "driver_buffer": "#FFF3E0",
    }

    df_cna    = df[df["mode"] == "agg_dynamic"].copy()
    scenarios = list(df_cna["scenario_id"].unique())

    # ── Calcul des valeurs pour chaque scénario ──────────────────────────────
    table_data = []
    row_colors = []

    for sc_id in scenarios:
        row = df_cna[df_cna["scenario_id"] == sc_id].iloc[0]

        viol_total    = float(row["psdb_viol_pct"])
        bypass_count  = float(row.get("bypass_count",    0))
        total_req     = float(row.get("total_requests",  1))
        viol_byp_rate = float(row.get("viol_bypass_pct",   0.0))
        viol_buf_rate = float(row.get("viol_buffered_pct", 0.0))

        bypass_share   = bypass_count / total_req if total_req > 0 else 0.0
        buffered_share = 1.0 - bypass_share

        viol_byp_global = (viol_byp_rate / 100.0) * bypass_share  * 100.0
        viol_buf_global = (viol_buf_rate / 100.0) * buffered_share * 100.0
        no_viol_global  = max(0.0, 100.0 - viol_byp_global - viol_buf_global)

        if viol_total < 2.0:
            driver      = "✓ OK"
            driver_color = COLORS["driver_ok"]
        elif viol_byp_global >= viol_buf_global:
            driver      = "BYPASS"
            driver_color = COLORS["driver_bypass"]
        else:
            driver      = "BUFFER"
            driver_color = COLORS["driver_buffer"]

        table_data.append([
            f"{sc_id} — {row['scenario_name']}",
            f"n={int(row['n_ues'])}  |  {row['load_profile']}  |  NEF={row['nef_profile']}  |  psdb={row['psdb_profile']}",
            f"{no_viol_global:.1f}%",
            f"{viol_byp_global:.1f}%",
            f"{viol_buf_global:.1f}%",
            f"{viol_total:.1f}%",
            driver,
        ])
        row_colors.append(driver_color)

    # ── Création de la figure ────────────────────────────────────────────────
    col_labels = [
        "Scenario",
        "Configuration",
        "🟢 No Violation",
        "🔴 Bypass Viol.",
        "🟠 Buffer Viol.",
        "Total Viol.",
        "Driver",
    ]
    col_widths = [0.16, 0.30, 0.11, 0.11, 0.11, 0.10, 0.09]

    fig, ax = plt.subplots(figsize=(18, 5))
    ax.axis("off")
    fig.suptitle(
        "CNA — PSDB Violation Source Breakdown per Scenario",
        fontsize=16, fontweight="bold", y=1.02,
    )

    tbl = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(12)
    tbl.scale(1, 2.4)

    # Style header
    for col_idx in range(len(col_labels)):
        cell = tbl[0, col_idx]
        cell.set_facecolor(COLORS["header"])
        cell.set_text_props(color="white", fontweight="bold", fontsize=12)
        cell.set_edgecolor("white")

    # Style data rows
    for row_idx, (bg_color, data_row) in enumerate(zip(row_colors, table_data), start=1):
        driver_val = data_row[6]
        for col_idx in range(len(col_labels)):
            cell = tbl[row_idx, col_idx]
            cell.set_edgecolor("#DDDDDD")

            # Colonne Driver → couleur spécifique
            if col_idx == 6:
                cell.set_facecolor(bg_color)
                cell.set_text_props(fontweight="bold", fontsize=12)
            # Colonne No Violation → vert clair
            elif col_idx == 2:
                cell.set_facecolor("#E8F5E9")
            # Colonne Bypass Viol. → rouge clair
            elif col_idx == 3:
                cell.set_facecolor("#FFEBEE")
            # Colonne Buffer Viol. → orange clair
            elif col_idx == 4:
                cell.set_facecolor("#FFF3E0")
            # Colonne Total Viol. → gris
            elif col_idx == 5:
                cell.set_facecolor("#ECEFF1")
                cell.set_text_props(fontweight="bold")
            # Autres colonnes → alternance pair/impair
            else:
                cell.set_facecolor(COLORS["row_even"] if row_idx % 2 == 0
                                   else COLORS["row_odd"])

    # Largeurs de colonnes
    for col_idx, width in enumerate(col_widths):
        tbl.auto_set_column_width(col_idx)
        for row_idx in range(len(table_data) + 1):
            tbl[row_idx, col_idx].set_width(width)

    # Légende en bas
    legend_text = (
        "🟢 No Violation : requêtes sans dépassement PSDB    "
        "🔴 Bypass Violation : psdb résiduel < seuil adaptatif à l'arrivée    "
        "🟠 Buffer Violation : fenêtre d'agrégation trop longue"
    )
    fig.text(0.5, -0.04, legend_text,
             ha="center", fontsize=10, color="#555555",
             style="italic")

    plt.tight_layout()
    plt.savefig("fig7_violation_table.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  PNG → fig7_violation_table.png")


if __name__ == "__main__":
    asyncio.run(main())
