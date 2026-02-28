#!/usr/bin/env python3
"""
NEF_simulator.py — Baseline vs Aggregation + run_summary.csv
Version 2026-02-26_v3_dynamic_buffer

FIXES vs v2_fixed :
  [1] B_MAX_BY_SERVICE : taille max buffer par service
      (qos_boost=3, pose_ul=6, video_dl=10) — flush volumétrique
  [2] _estimate_nef_lat() : borne haute window = Δ_s - E[T_NEF](ρ)
      dynamique au lieu de 50ms fixe
  [3] add_request() : fenêtre contrainte par la requête la plus urgente
      du buffer (min PSDB résiduel sur toutes les requêtes présentes)
  [4] Triple critère de flush :
      priorité high OR fenêtre PSDB expirée OR b_max atteint
  [5] recent_viol_rate EMA : 8ème feature CatBoost — boucle fermée
      P_viol → b* (contrôleur intégral)
  [6] MODEL_FEATURE_COLS : 8 features alignées avec train_catboost v3
"""

import asyncio
import time
import random
import argparse
from pathlib import Path
from collections import deque
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

BASE_DIR       = Path(__file__).resolve().parent
SCRIPT_VERSION = "2026-02-26_v3_dynamic_buffer"

# ---------------------------------------------------------------------------
# PSDB targets (ms) par profil et service
# ---------------------------------------------------------------------------
PSDB_TARGETS = {
    "strict":    {"video_dl": 50,  "pose_ul": 20,  "qos_boost": 10},
    "realistic": {"video_dl": 300, "pose_ul": 200, "qos_boost": 150},
    "mixed":     {"video_dl": 300, "pose_ul": 200, "qos_boost": 10},
}

# Facteur de pondération latence NEF par service (f_s)
SERVICE_NEF_FACTOR = {"video_dl": 1.0, "pose_ul": 0.6, "qos_boost": 0.2}

# [FIX 1] Taille max buffer par service
B_MAX_BY_SERVICE = {
    "qos_boost": 3,
    "pose_ul":   6,
    "video_dl":  10,
}

# 8 features alignées avec train_catboost v3
MODEL_FEATURE_COLS = [
    "load_history",
    "psdb_ms_target",
    "burst_flag",
    "n_ues_norm",
    "req_rate",
    "nef_load_est",
    "priority_score",
    "recent_viol_rate",
]

PRIORITY_SCORE = {"high": 3, "med": 2, "low": 1}


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def pick_psdb(profile: str, service_type: str) -> int:
    return PSDB_TARGETS[profile][service_type]


def nef_profile_params(name: str) -> dict:
    profiles = {
        "fast":   dict(normal_min_ms=2.0,  normal_max_ms=8.0,
                       overload_base_ms=20.0,  overload_exp_mean_ms=40.0),
        "medium": dict(normal_min_ms=8.0,  normal_max_ms=15.0,
                       overload_base_ms=30.0,  overload_exp_mean_ms=60.0),
        "slow":   dict(normal_min_ms=20.0, normal_max_ms=50.0,
                       overload_base_ms=80.0,  overload_exp_mean_ms=120.0),
    }
    if name not in profiles:
        raise ValueError(f"Unknown nef_profile: {name}")
    return profiles[name]


def load_catboost_model(model_rel_path: str):
    if CatBoostRegressor is None:
        raise ImportError("pip install catboost")
    model_path = (BASE_DIR / model_rel_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Modele introuvable: {model_path}")
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    print(f"[CatBoost] Modele charge depuis {model_path}")
    return model


# =============================================================================
class NEFSimulator:
# =============================================================================
    def __init__(self, nef_profile: str,
                 overload_threshold: float = 0.80, seed: int = 42):
        p = nef_profile_params(nef_profile)
        self.normal_min_ms        = p["normal_min_ms"]
        self.normal_max_ms        = p["normal_max_ms"]
        self.overload_base_ms     = p["overload_base_ms"]
        self.overload_exp_mean_ms = p["overload_exp_mean_ms"]
        self.rng                  = np.random.default_rng(seed)
        self.load                 = 0.0
        self.overload_threshold   = overload_threshold
        self.stats = {
            "calls":          0,
            "viol_psdb":      0,
            "lat_history_ms": deque(maxlen=2000),
        }
        self._lock = asyncio.Lock()

    async def call(self, batch_size: int, realtime: bool) -> Dict:
        async with self._lock:
            self.load = min(1.0, self.load + 0.05 * (1.0 + batch_size / 5.0))
            self.stats["calls"] += 1
            if self.load > self.overload_threshold:
                lat_ms = float(
                    self.overload_base_ms
                    + self.rng.exponential(self.overload_exp_mean_ms)
                )
            else:
                lat_ms = float(
                    self.rng.uniform(self.normal_min_ms, self.normal_max_ms)
                )
            self.load *= 0.95
            self.stats["lat_history_ms"].append(lat_ms)
            load_val = self.load
        if realtime:
            await asyncio.sleep(lat_ms / 1000.0)
        return {"nef_lat_ms": lat_ms, "load_peak": load_val}

    def get_load_estimate(self) -> float:
        """Expose la charge NEF courante (feature nef_load_est)."""
        return float(self.load)

    def estimate_lat_ms(self) -> float:
        """[FIX 2] E[T_NEF](ρ) analytique pour borne PSDB résiduelle.
           Remplace la borne fixe 50ms.
        """
        if self.load > self.overload_threshold:
            return self.overload_base_ms + self.overload_exp_mean_ms
        return (self.normal_min_ms + self.normal_max_ms) / 2.0


# =============================================================================
class DynamicBuffer:
# =============================================================================
    def __init__(self, model, nef: NEFSimulator,
                 policy: str, base_timeout_s: float):
        self.model          = model
        self.nef            = nef
        self.policy         = policy
        self.base_timeout_s = base_timeout_s
        self.buffer: List[Dict] = []
        self.stats = {
            "batches_flushed":   0,
            "total_saved_calls": 0,
        }
        self._lock = asyncio.Lock()

        # [FIX 5] EMA taux de violations — boucle de feedback fermée
        self.recent_viol_rate: float = 0.0

    # ------------------------------------------------------------------
    # [FIX 2] Borne PSDB résiduelle dynamique
    # ------------------------------------------------------------------
    def _psdb_residual_ms(self, psdb_target_ms: float,
                          service_type: str) -> float:
        """w_max_s(t) = Δ_s - E[T_NEF](ρ(t)) * f_s"""
        estimated_nef_lat = self.nef.estimate_lat_ms()
        f_s = SERVICE_NEF_FACTOR[service_type]
        return max(2.0, psdb_target_ms - estimated_nef_lat * f_s)

    # ------------------------------------------------------------------
    # [FIX 3] Fenêtre contrainte par la requête la plus urgente du buffer
    # ------------------------------------------------------------------
    def _tightest_window_ms(self) -> float:
        """w_s*(t) = min_{r ∈ buffer}(Δ_{r_s} - E[T_NEF](ρ) * f_{r_s})"""
        return min(
            self._psdb_residual_ms(
                float(r["psdb_ms_target"]), r["service_type"]
            )
            for r in self.buffer
        )

    # ------------------------------------------------------------------
    # [FIX 1] b_max selon service dominant dans le buffer
    # ------------------------------------------------------------------
    def _b_max(self) -> int:
        counts = {}
        for r in self.buffer:
            counts[r["service_type"]] = counts.get(r["service_type"], 0) + 1
        dominant = max(counts, key=counts.get)
        return B_MAX_BY_SERVICE[dominant]

    # ------------------------------------------------------------------
    def _build_features(self, req: Dict) -> np.ndarray:
        """[FIX 5] 8 features — recent_viol_rate pour boucle fermée."""
        return np.array([[
            req["load_history"],
            req["psdb_ms_target"],
            req["burst_flag"],
            req["n_ues_norm"],
            req["req_rate"],
            req["nef_load_est"],
            req["priority_score"],
            self.recent_viol_rate,
        ]], dtype=float)

    def _get_window(self, req: Dict) -> float:
        """Prédit la fenêtre optimale en secondes.
           Borne haute dynamique (PSDB résiduel) au lieu de 50ms fixe.
        """
        if self.policy == "fixed":
            return clamp(self.base_timeout_s, 0.002, 0.05)

        # [FIX 2] Borne haute dynamique par service de la requête courante
        hi_bound_ms = self._psdb_residual_ms(
            float(req["psdb_ms_target"]), req["service_type"]
        )

        if self.model is not None:
            window_ms = clamp(
                float(self.model.predict(self._build_features(req))[0]),
                2.0, hi_bound_ms
            )
        else:
            # Fallback heuristique si pas de modèle
            prio_map = {"high": 0.2, "med": 1.0, "low": 3.0}
            type_map = {"video_dl": 0.8, "pose_ul": 1.2, "qos_boost": 0.5}
            window_ms = clamp(
                self.base_timeout_s * 1000.0
                * prio_map[req["priority"]]
                * type_map[req["service_type"]],
                2.0, hi_bound_ms
            )
        return window_ms / 1000.0

    # ------------------------------------------------------------------
    async def add_request(self, req, batch_rows, req_rows,
                          trace_rows, realtime):
        async with self._lock:
            req["arrival_ts"] = time.time()
            self.buffer.append(req)

            # [FIX 3] Fenêtre = min PSDB résiduel sur TOUT le buffer
            tightest_window_s = self._tightest_window_ms() / 1000.0

            # [FIX 1] b_max dynamique selon service dominant
            b_max = self._b_max()

            oldest_wait_s = time.time() - self.buffer[0]["arrival_ts"]

            # [FIX 4] Triple critère de flush
            should_flush = (
                any(r["priority"] == "high" for r in self.buffer)
                or oldest_wait_s >= tightest_window_s
                or len(self.buffer) >= b_max
            )

        if should_flush:
            window_s = self._get_window(req)
            await self.flush(window_s, batch_rows, req_rows,
                             trace_rows, realtime)

    # ------------------------------------------------------------------
    async def flush(self, window_s, batch_rows, req_rows,
                    trace_rows, realtime):
        async with self._lock:
            if not self.buffer:
                return
            batch       = self.buffer
            self.buffer = []

        flush_start = time.time()
        nef_resp    = await self.nef.call(
            batch_size=len(batch), realtime=realtime
        )
        nef_lat_ms = float(nef_resp["nef_lat_ms"])
        load_peak  = float(nef_resp["load_peak"])

        waits, e2es, viols = [], [], []
        for r in batch:
            w_ms = (flush_start - r["arrival_ts"]) * 1000.0
            e_ms = w_ms + nef_lat_ms * SERVICE_NEF_FACTOR[r["service_type"]]
            viol = 1 if e_ms > float(r["psdb_ms_target"]) else 0
            waits.append(w_ms)
            e2es.append(e_ms)
            viols.append(viol)
            per_req = {
                "ue_id":             r["ue_id"],
                "priority":          r["priority"],
                "service_type":      r["service_type"],
                "psdb_ms_target":    r["psdb_ms_target"],
                "wait_ms":           w_ms,
                "nef_lat_ms":        nef_lat_ms * SERVICE_NEF_FACTOR[r["service_type"]],
                "e2e_ms":            e_ms,
                "psdb_viol":         viol,
                "batch_size_actual": len(batch),
            }
            req_rows.append(per_req)
            if trace_rows is not None:
                trace_rows.append(per_req)

        # [FIX 5] EMA violations — boucle de feedback fermée
        batch_viol_rate      = float(np.mean(viols)) if viols else 0.0
        self.recent_viol_rate = (
            0.9 * self.recent_viol_rate + 0.1 * batch_viol_rate
        )

        saved = len(batch) - 1
        self.stats["batches_flushed"]   += 1
        self.stats["total_saved_calls"] += max(0, saved)

        batch_rows.append({
            "batch_size_actual": len(batch),
            "window_pred_ms":    window_s * 1000.0,
            "nef_lat_ms":        nef_lat_ms,
            "mean_wait_ms":      float(np.mean(waits))          if waits else 0.0,
            "p95_e2e_ms":        float(np.quantile(e2es, 0.95)) if e2es else float("nan"),
            "mean_e2e_ms":       float(np.mean(e2es))           if e2es else float("nan"),
            "psdb_viol":         float(np.mean(viols))          if viols else 0.0,
            "load_peak":         load_peak,
            "saved_calls":       saved,
            "recent_viol_rate":  self.recent_viol_rate,
        })


# =============================================================================
def make_req(ue_id: int, args, nef_load_estimate: float) -> Dict:
# =============================================================================
    svc  = random.choices(
        ["video_dl", "pose_ul", "qos_boost"], weights=[0.6, 0.3, 0.1]
    )[0]
    prio = random.choices(
        ["high", "med", "low"], weights=[0.2, 0.5, 0.3]
    )[0]
    is_stress = (args.load_profile == "stress")
    return {
        "ue_id":          ue_id,
        "service_type":   svc,
        "priority":       prio,
        "psdb_ms_target": pick_psdb(args.psdb_profile, svc),
        "load_history":   float(np.clip(
            np.random.normal(
                0.6 + (0.15 if is_stress else 0.0), 0.15
            ), 0.0, 1.0
        )),
        "burst_flag":     1 if random.random() < (
            0.30 if is_stress else 0.15
        ) else 0,
        "n_ues_norm":     round(args.n_ues / 500.0, 4),
        "req_rate":       5.0 if is_stress else 1.0,
        "nef_load_est":   round(nef_load_estimate, 4),
        "priority_score": PRIORITY_SCORE[prio],
        # recent_viol_rate injecté dynamiquement via DynamicBuffer._build_features()
    }


# =============================================================================
async def simulate_xr_ue(ue_id, args, mode, nef, sem, buffer_ml,
                          baseline_rows, agg_batch_rows,
                          agg_req_rows, agg_trace_rows):
# =============================================================================
    async with sem:
        t0 = time.time()
        while time.time() - t0 < args.duration_s:
            req = make_req(ue_id, args, nef.get_load_estimate())

            if mode == "baseline":
                nef_resp   = await nef.call(
                    batch_size=1, realtime=bool(args.realtime)
                )
                nef_lat_ms = float(nef_resp["nef_lat_ms"])
                e2e_ms     = nef_lat_ms * SERVICE_NEF_FACTOR[req["service_type"]]
                viol       = 1 if e2e_ms > float(req["psdb_ms_target"]) else 0
                nef.stats["viol_psdb"] += viol
                baseline_rows.append({
                    "ue_id":          ue_id,
                    "priority":       req["priority"],
                    "service_type":   req["service_type"],
                    "psdb_ms_target": req["psdb_ms_target"],
                    "nef_lat_ms":     e2e_ms,
                    "wait_ms":        0.0,
                    "e2e_ms":         e2e_ms,
                    "psdb_viol":      viol,
                })
            else:
                await buffer_ml.add_request(
                    req=req,
                    batch_rows=agg_batch_rows,
                    req_rows=agg_req_rows,
                    trace_rows=agg_trace_rows,
                    realtime=bool(args.realtime),
                )

            if args.realtime:
                await asyncio.sleep(
                    random.uniform(0.16, 0.24)
                    if args.load_profile == "stress"
                    else random.uniform(0.8, 1.2)
                )


# =============================================================================
def write_run_summary(out_dir, args, mode, policy,
                      df_req, nef_calls, mean_batch):
# =============================================================================
    summary = {
        "psdb_profile":   args.psdb_profile,
        "nef_profile":    args.nef_profile,
        "load_profile":   args.load_profile,
        "mode":           mode,
        "policy":         policy,
        "n_ues":          int(args.n_ues),
        "total_requests": int(len(df_req)),
        "nef_calls":      int(nef_calls),
        "mean_batch":     float(mean_batch),
        "p95_e2e_ms":     float(df_req["e2e_ms"].quantile(0.95))
                          if len(df_req) else float("nan"),
        "p99_e2e_ms":     float(df_req["e2e_ms"].quantile(0.99))
                          if len(df_req) else float("nan"),
        "psdb_viol_pct":  float(df_req["psdb_viol"].mean() * 100)
                          if len(df_req) else float("nan"),
        "p95_wait_ms":    float(df_req["wait_ms"].quantile(0.95))
                          if len(df_req) else float("nan"),
        "p95_nef_ms":     float(df_req["nef_lat_ms"].quantile(0.95))
                          if len(df_req) else float("nan"),
    }
    pd.DataFrame([summary]).to_csv(out_dir / "run_summary.csv", index=False)


# =============================================================================
async def main_async(args):
# =============================================================================
    print(f"[NEF_simulator] version={SCRIPT_VERSION}")
    print(f"  psdb={args.psdb_profile} | nef={args.nef_profile} | "
          f"load={args.load_profile} | mode={args.mode} | "
          f"n_ues={args.n_ues} | max_concurrency={args.max_concurrency}")

    out_dir = (BASE_DIR / args.out_dir).resolve()
    ensure_dir(out_dir)

    if args.mode in ("agg_fix_window", "agg_dynamic"):
        args.policy = "fixed" if args.mode == "agg_fix_window" else "dynamic"
        args.mode   = "agg"

    mode   = args.mode
    policy = args.policy if mode == "agg" else "none"
    nef    = NEFSimulator(
        nef_profile=args.nef_profile,
        overload_threshold=0.80,
        seed=args.seed,
    )
    model = None
    if mode == "agg":
        model = load_catboost_model(args.model_path)

    buffer_ml = (
        DynamicBuffer(
            model, nef,
            policy=args.policy,
            base_timeout_s=args.base_timeout_s,
        )
        if mode == "agg" else None
    )

    baseline_rows:  List[Dict] = []
    agg_batch_rows: List[Dict] = []
    agg_req_rows:   List[Dict] = []
    agg_trace_rows: Optional[List[Dict]] = (
        [] if args.save_traces else None
    )

    sem = asyncio.Semaphore(args.max_concurrency)
    print(f"  Lancement {args.n_ues} UEs "
          f"(concurrence max={args.max_concurrency})...")

    tasks = [
        asyncio.create_task(simulate_xr_ue(
            i + 1, args, mode, nef, sem, buffer_ml,
            baseline_rows, agg_batch_rows,
            agg_req_rows, agg_trace_rows,
        ))
        for i in range(args.n_ues)
    ]
    await asyncio.gather(*tasks)

    # Flush final — vider les requêtes résiduelles en buffer
    if mode == "agg" and buffer_ml is not None:
        await buffer_ml.flush(
            window_s=args.base_timeout_s,
            batch_rows=agg_batch_rows,
            req_rows=agg_req_rows,
            trace_rows=agg_trace_rows,
            realtime=bool(args.realtime),
        )

    # ------------------------------------------------------------------
    # Résultats
    # ------------------------------------------------------------------
    if mode == "baseline":
        df = pd.DataFrame(baseline_rows)
        df.to_csv(out_dir / "logs_baseline.csv", index=False)
        write_run_summary(
            out_dir, args, "baseline", "none", df,
            nef.stats["calls"], 1.0,
        )
        print(f"\n  BASELINE RESULTS :")
        print(f"    total_req    = {len(df)}")
        print(f"    nef_calls    = {nef.stats['calls']}")
        print(f"    p95_e2e      = {df['e2e_ms'].quantile(0.95):.1f} ms")
        print(f"    p99_e2e      = {df['e2e_ms'].quantile(0.99):.1f} ms")
        print(f"    psdb_viol    = {df['psdb_viol'].mean()*100:.1f} %")
    else:
        dfb   = pd.DataFrame(agg_batch_rows)
        dfreq = pd.DataFrame(agg_req_rows)
        dfb.to_csv(out_dir / "logs_agg.csv", index=False)
        mean_batch = (
            float(dfb["batch_size_actual"].mean()) if len(dfb)
            else (
                float(len(dfreq)) / nef.stats["calls"]
                if nef.stats["calls"] else float("nan")
            )
        )
        write_run_summary(
            out_dir, args, "agg", args.policy,
            dfreq, nef.stats["calls"], mean_batch,
        )
        signaling_reduction = (
            (1.0 - nef.stats["calls"] / len(dfreq)) * 100
            if len(dfreq) > 0 else 0.0
        )
        print(f"\n  AGG ({args.policy}) RESULTS :")
        print(f"    total_req          = {len(dfreq)}")
        print(f"    nef_calls          = {nef.stats['calls']}")
        print(f"    mean_batch         = {mean_batch:.2f}")
        print(f"    signaling_reduction= {signaling_reduction:.1f} %")
        print(f"    p95_e2e            = {dfreq['e2e_ms'].quantile(0.95):.1f} ms")
        print(f"    psdb_viol          = {dfreq['psdb_viol'].mean()*100:.1f} %")
        if agg_trace_rows is not None:
            pd.DataFrame(agg_trace_rows).to_csv(
                out_dir / "traces_agg.csv", index=False
            )


# =============================================================================
def parse_args():
# =============================================================================
    p = argparse.ArgumentParser(description="NEF Aggregation Simulator v3")
    p.add_argument("--mode",
                   choices=["baseline", "agg", "agg_fix_window", "agg_dynamic"],
                   default="agg_dynamic")
    p.add_argument("--policy",
                   choices=["fixed", "dynamic"], default="dynamic")
    p.add_argument("--base_timeout_s",  type=float, default=0.010)
    p.add_argument("--n_ues",           type=int,   default=100)
    p.add_argument("--duration_s",      type=int,   default=60)
    p.add_argument("--max_concurrency", type=int,   default=50)
    p.add_argument("--out_dir",         type=str,   default="out_run")
    p.add_argument("--model_path",      type=str,
                   default="nef_batch_predictor/nef_batch_model.cbm")
    p.add_argument("--psdb_profile",
                   choices=["strict", "realistic", "mixed"],
                   default="realistic")
    p.add_argument("--nef_profile",
                   choices=["fast", "medium", "slow"],
                   default="medium")
    p.add_argument("--load_profile",
                   choices=["nominal", "stress"],
                   default="nominal")
    p.add_argument("--realtime",    type=int, default=1)
    p.add_argument("--save_traces", type=int, default=0)
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main_async(args))
