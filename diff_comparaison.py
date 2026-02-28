#!/usr/bin/env python3
"""
diff_comparaison.py — CNA vs State-of-the-Art Baselines
Version 2026-02-27_v3_final

Corrections :
  [FIX-1] FixedWindowBuffer reimplementé localement — plus d'import DynamicBuffer
           → supprime AttributeError 'DynamicBuffer has no attribute process'
  [FIX-2] PSDB mixed qos_boost aligné v3 : 10ms → 50ms
  [FIX-3] flush_residual unifié pour tous les types de buffer
  [FIX-4] simulate_ue_sota : dispatch unifié via .process() sur tous les objets
  [FIX-5] CNADynamicBuffer bypass threshold : 5ms → 15ms (cohérence v3)
  [FIX-6] NEFSimulator : overload_threshold par profil (slow=0.75)
"""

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

# =============================================================================
# CONFIG — aligné benchmark_scenarios v3/v4
# =============================================================================
BASE_DIR = Path("C:/Users/skhalil_37365/Documents/NEF AGG 3")
SCRIPT_VERSION = "2026-02-27_v3_final"

# [FIX-2] mixed qos_boost 10ms → 50ms (3GPP TS 22.261 XR interactif)
PSDB_TARGETS = {
    "realistic": {"video_dl": 300, "pose_ul": 200, "qos_boost": 150},
    "mixed":     {"video_dl": 300, "pose_ul": 200, "qos_boost": 50},
}
SERVICE_NEF_FACTOR = {"video_dl": 1.0, "pose_ul": 0.6, "qos_boost": 0.2}
B_MAX_BY_SERVICE   = {"qos_boost": 3, "pose_ul": 6, "video_dl": 10}
PRIORITY_SCORE     = {"high": 3, "med": 2, "low": 1}

SCENARIOS = [
    {"id": "S1", "name": "AR Light",
     "n_ues": 50,  "load_profile": "nominal",
     "nef_profile": "fast",   "psdb_profile": "realistic", "duration_s": 45},
    {"id": "S2", "name": "VR Standard",
     "n_ues": 100, "load_profile": "nominal",
     "nef_profile": "medium", "psdb_profile": "realistic", "duration_s": 45},
    {"id": "S4", "name": "XR Fast Core",
     "n_ues": 200, "load_profile": "stress",
     "nef_profile": "fast",   "psdb_profile": "mixed",     "duration_s": 45},
    {"id": "S5", "name": "XR Massive",
     "n_ues": 500, "load_profile": "stress",
     "nef_profile": "medium", "psdb_profile": "realistic", "duration_s": 45},
]

MODES = ["raw_baseline", "token_bucket", "red_aqm",
         "pie_aqm", "fixed_window", "cna_dynamic"]


# =============================================================================
# NEFSimulator — [FIX-6] overload_threshold par profil
# =============================================================================
def nef_profile_params(name: str) -> dict:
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
        self.stats                = {"calls": 0,
                                     "lat_history_ms": deque(maxlen=5000)}
        self._lock                = asyncio.Lock()

    async def call(self, batch_size, realtime=False):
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
        if realtime:
            await asyncio.sleep(lat_ms / 1000.0)
        return {"nef_lat_ms": lat_ms, "load_peak": self.load}

    def get_load_estimate(self):
        return float(self.load)

    def estimate_lat_ms(self):
        if self.load > self.overload_threshold:
            return self.overload_base_ms + self.overload_exp_mean_ms
        return (self.normal_min_ms + self.normal_max_ms) / 2.0


# =============================================================================
# Mixin flush commun — évite la duplication dans B1/B2/B3/B4
# =============================================================================
class _FlushMixin:
    """Fournit _do_flush() et flush_residual() à toutes les classes buffer."""

    async def _do_flush(self, batch, req_rows, batch_rows):
        if not batch:
            return
        flush_start = time.time()
        nef_resp    = await self.nef.call(len(batch), realtime=False)
        nef_lat_ms  = float(nef_resp["nef_lat_ms"])
        self.stats["calls"] += 1
        for r in batch:
            w_ms = (flush_start - r.get("arrival_ts", flush_start)) * 1000.0
            e2e  = w_ms + SERVICE_NEF_FACTOR[r["service_type"]] * nef_lat_ms
            viol = 1 if e2e > r["psdb_ms_target"] else 0
            req_rows.append({
                "wait_ms": w_ms, "e2e_ms": e2e, "psdb_viol": viol,
                "batch_size": len(batch),
                "service_type": r["service_type"],
                "priority":     r["priority"],
            })
        if batch_rows is not None:
            batch_rows.append({"batch_size": len(batch),
                                "nef_lat_ms": nef_lat_ms})

    async def flush_residual(self, req_rows, batch_rows):
        buf = getattr(self, "buffer", [])
        if buf:
            await self._do_flush(buf, req_rows, batch_rows)
            self.buffer = []


# =============================================================================
# B0 — Raw Baseline
# =============================================================================
class RawBaseline(_FlushMixin):
    """B0 : 1 requête = 1 appel NEF. Ref : comportement AF sans contrôle."""

    def __init__(self, nef):
        self.nef    = nef
        self.buffer = []
        self.stats  = {"calls": 0}

    async def process(self, req, req_rows, batch_rows=None):
        nef_resp   = await self.nef.call(1, realtime=False)
        nef_lat_ms = float(nef_resp["nef_lat_ms"])
        e2e_ms     = nef_lat_ms * SERVICE_NEF_FACTOR[req["service_type"]]
        viol       = 1 if e2e_ms > req["psdb_ms_target"] else 0
        self.stats["calls"] += 1
        req_rows.append({
            "wait_ms": 0.0, "e2e_ms": e2e_ms, "psdb_viol": viol,
            "batch_size": 1, "service_type": req["service_type"],
            "priority": req["priority"],
        })


# =============================================================================
# B1 — Token Bucket (RFC 2697)
# =============================================================================
class TokenBucketBuffer(_FlushMixin):
    """
    B1 : Token Bucket adapté signalisation NEF.
    Ref : RFC 2697 (srTCM) / 3GPP TS 23.503 PCC rate control.
    Paramètres : r = taux tokens/s, b = taille burst max.
    """

    def __init__(self, nef, rate_per_sec=20.0, burst_size=5):
        self.nef         = nef
        self.rate        = rate_per_sec
        self.burst_size  = burst_size
        self.tokens      = float(burst_size)
        self.last_refill = time.time()
        self.buffer      = []
        self.stats       = {"calls": 0, "bypass_count": 0}
        self._lock       = asyncio.Lock()

    def _refill(self):
        now          = time.time()
        self.tokens  = min(self.burst_size,
                           self.tokens + (now - self.last_refill) * self.rate)
        self.last_refill = now

    async def process(self, req, req_rows, batch_rows):
        batch = None
        async with self._lock:
            self._refill()
            req["arrival_ts"] = time.time()
            if req["priority"] == "high":
                self.stats["bypass_count"] += 1
                self.tokens = max(0.0, self.tokens - 1.0)
                batch = [req]
            elif self.tokens >= 1.0:
                self.tokens -= 1.0
                batch = self.buffer + [req]
                self.buffer = []
            else:
                self.buffer.append(req)
                if len(self.buffer) >= max(B_MAX_BY_SERVICE.values()):
                    batch       = self.buffer
                    self.buffer = []
        if batch:
            await self._do_flush(batch, req_rows, batch_rows)


# =============================================================================
# B2 — RED-AQM (Floyd & Jacobson 1993)
# =============================================================================
class REDAQMBuffer(_FlushMixin):
    """
    B2 : Random Early Detection adapté NEF.
    Ref : Floyd & Jacobson 1993 ; adaptation 5G core (drop → flush anticipé).
    Params standards : min_th=0.4*b_max, max_th=0.9*b_max, max_p=0.5, w_q=0.002.
    """

    def __init__(self, nef, min_th_ratio=0.4, max_th_ratio=0.9,
                 max_p=0.5, w_q=0.002):
        self.nef          = nef
        self.min_th_ratio = min_th_ratio
        self.max_th_ratio = max_th_ratio
        self.max_p        = max_p
        self.w_q          = w_q
        self.avg_q        = 0.0
        self.buffer       = []
        self.stats        = {"calls": 0, "early_flushes": 0}
        self._lock        = asyncio.Lock()

    def _drop_prob(self, avg_q, b_max):
        min_th = self.min_th_ratio * b_max
        max_th = self.max_th_ratio * b_max
        if avg_q < min_th:    return 0.0
        if avg_q >= max_th:   return 1.0
        return self.max_p * (avg_q - min_th) / (max_th - min_th)

    async def process(self, req, req_rows, batch_rows):
        batch = None
        async with self._lock:
            req["arrival_ts"] = time.time()
            self.buffer.append(req)
            self.avg_q = ((1 - self.w_q) * self.avg_q
                          + self.w_q * len(self.buffer))
            min_psdb = min(r["psdb_ms_target"] for r in self.buffer)
            b_max    = 2 if min_psdb <= 50 else (3 if min_psdb <= 150 else 10)
            p_flush  = self._drop_prob(self.avg_q, b_max)
            should_flush = (
                any(r["priority"] == "high" for r in self.buffer)
                or len(self.buffer) >= b_max
                or (random.random() < p_flush and len(self.buffer) >= 2)
            )
            if should_flush:
                if p_flush > 0 and len(self.buffer) < b_max:
                    self.stats["early_flushes"] += 1
                batch       = self.buffer
                self.buffer = []
        if batch:
            await self._do_flush(batch, req_rows, batch_rows)


# =============================================================================
# B3 — PIE-AQM (RFC 8033)
# =============================================================================
class PIEAQMBuffer(_FlushMixin):
    """
    B3 : PIE — Proportional Integral controller Enhanced.
    Ref : Pan et al. RFC 8033 (2017).
    Contrôleur PI : p ← p + α*(cur_delay-target) + β*(cur_delay-prev_delay).
    Params RFC 8033 : target=15ms, α=0.125, β=1.25, T_update=15ms.
    """

    def __init__(self, nef, target_delay_ms=15.0, alpha=0.125, beta=1.25):
        self.nef           = nef
        self.target_delay  = target_delay_ms
        self.alpha         = alpha
        self.beta          = beta
        self.drop_prob     = 0.0
        self.prev_qdelay   = 0.0
        self.cur_qdelay    = 0.0
        self.last_update   = time.time()
        self.tupdate       = 0.015
        self.buffer        = []
        self.stats         = {"calls": 0, "pi_adjustments": 0}
        self._lock         = asyncio.Lock()

    def _update_pi(self):
        now = time.time()
        if now - self.last_update < self.tupdate:
            return
        self.cur_qdelay = (
            float(np.mean([(now - r["arrival_ts"]) * 1000.0
                           for r in self.buffer if "arrival_ts" in r]))
            if self.buffer else 0.0
        )
        delta_p = (self.alpha * (self.cur_qdelay - self.target_delay)
                   + self.beta  * (self.cur_qdelay - self.prev_qdelay))
        self.drop_prob    = clamp(self.drop_prob + delta_p / 1000.0, 0.0, 1.0)
        self.prev_qdelay  = self.cur_qdelay
        self.last_update  = now
        self.stats["pi_adjustments"] += 1

    async def process(self, req, req_rows, batch_rows):
        batch = None
        async with self._lock:
            req["arrival_ts"] = time.time()
            self.buffer.append(req)
            self._update_pi()
            min_psdb = min(r["psdb_ms_target"] for r in self.buffer)
            b_max    = 2 if min_psdb <= 50 else (3 if min_psdb <= 150 else 10)
            should_flush = (
                any(r["priority"] == "high" for r in self.buffer)
                or len(self.buffer) >= b_max
                or (random.random() < self.drop_prob and len(self.buffer) >= 2)
            )
            if should_flush:
                batch       = self.buffer
                self.buffer = []
        if batch:
            await self._do_flush(batch, req_rows, batch_rows)


# =============================================================================
# B4 — Fixed Window  [FIX-1] : réimplémenté localement, PLUS d'import externe
# =============================================================================
class FixedWindowBuffer(_FlushMixin):
    """
    B4 : Fenêtre fixe 10ms.
    Réimplémenté localement pour éviter tout import de benchmark_scenarios.
    Interface identique aux autres buffers : .process() + .flush_residual().
    """

    BYPASS_THRESHOLD_MS = 15.0  # [FIX-5] cohérence v3

    def __init__(self, nef, window_ms=10.0):
        self.nef     = nef
        self.window_s = window_ms / 1000.0
        self.buffer  = []
        self.stats   = {"calls": 0, "bypass_count": 0}
        self._lock   = asyncio.Lock()

    def _psdb_residual_ms(self, psdb_ms, service_type):
        return max(0.0, psdb_ms
                   - self.nef.estimate_lat_ms() * SERVICE_NEF_FACTOR[service_type])

    def _b_max(self):
        if not self.buffer:
            return 3
        min_psdb = min(r["psdb_ms_target"] for r in self.buffer)
        if min_psdb <= 50:    return 2
        elif min_psdb <= 150: return 3
        counts = {}
        for r in self.buffer:
            counts[r["service_type"]] = counts.get(r["service_type"], 0) + 1
        return B_MAX_BY_SERVICE[max(counts, key=counts.get)]

    async def process(self, req, req_rows, batch_rows):
        # Bypass critique
        if self._psdb_residual_ms(req["psdb_ms_target"],
                                   req["service_type"]) < self.BYPASS_THRESHOLD_MS:
            self.stats["bypass_count"] += 1
            nef_resp   = await self.nef.call(1, False)
            nef_lat_ms = float(nef_resp["nef_lat_ms"])
            e2e_ms     = nef_lat_ms * SERVICE_NEF_FACTOR[req["service_type"]]
            viol       = 1 if e2e_ms > req["psdb_ms_target"] else 0
            self.stats["calls"] += 1
            req_rows.append({
                "wait_ms": 0.0, "e2e_ms": e2e_ms, "psdb_viol": viol,
                "batch_size": 1, "service_type": req["service_type"],
                "priority": req["priority"],
            })
            return

        batch = None
        async with self._lock:
            req["arrival_ts"] = time.time()
            self.buffer.append(req)
            b_max         = self._b_max()
            oldest_wait_s = time.time() - self.buffer[0]["arrival_ts"]
            should_flush  = (
                any(r["priority"] == "high" for r in self.buffer)
                or oldest_wait_s >= self.window_s
                or len(self.buffer) >= b_max
            )
            if should_flush:
                batch       = self.buffer
                self.buffer = []
        if batch:
            await self._do_flush(batch, req_rows, batch_rows)


# =============================================================================
# CNA — [FIX-5] bypass threshold 15ms
# =============================================================================
class CNADynamicBuffer(_FlushMixin):
    """CNA : CTMC + CatBoost + Triple Flush Controller — notre approche."""

    BYPASS_THRESHOLD_MS = 15.0  # [FIX-5]

    def __init__(self, model, nef, base_timeout_s=0.010):
        self.model            = model
        self.nef              = nef
        self.base_timeout_s   = base_timeout_s
        self.buffer           = []
        self.recent_viol_rate = 0.0
        self.stats            = {"calls": 0, "bypass_count": 0}
        self._lock            = asyncio.Lock()

    def _psdb_residual_ms(self, psdb_ms, service_type):
        return max(0.0, psdb_ms
                   - self.nef.estimate_lat_ms() * SERVICE_NEF_FACTOR[service_type])

    def _b_max(self):
        if not self.buffer:
            return 3
        min_psdb = min(r["psdb_ms_target"] for r in self.buffer)
        if min_psdb <= 50:    return 2
        elif min_psdb <= 150: return 3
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

    def _get_window(self, req):
        psdb_res = self._psdb_residual_ms(req["psdb_ms_target"],
                                          req["service_type"])
        hi_bound = max(2.0, psdb_res)
        if self.model is not None:
            w_ms = clamp(float(self.model.predict(
                self._build_features(req))[0]), 2.0, hi_bound)
        else:
            prio_map = {"high": 0.2, "med": 1.0, "low": 3.0}
            type_map = {"video_dl": 0.8, "pose_ul": 1.2, "qos_boost": 0.5}
            w_ms = clamp(self.base_timeout_s * 1000.0
                         * prio_map[req["priority"]]
                         * type_map[req["service_type"]],
                         2.0, hi_bound)
        safety = clamp(psdb_res / max(1.0, float(req["psdb_ms_target"])),
                       0.3, 1.0)
        w_ms *= safety
        if self.recent_viol_rate > 0.15:
            w_ms *= 0.6
        return clamp(w_ms, 2.0, hi_bound) / 1000.0

    async def process(self, req, req_rows, batch_rows):
        if self._psdb_residual_ms(req["psdb_ms_target"],
                                   req["service_type"]) < self.BYPASS_THRESHOLD_MS:
            self.stats["bypass_count"] += 1
            nef_resp   = await self.nef.call(1, False)
            nef_lat_ms = float(nef_resp["nef_lat_ms"])
            e2e_ms     = nef_lat_ms * SERVICE_NEF_FACTOR[req["service_type"]]
            viol       = 1 if e2e_ms > req["psdb_ms_target"] else 0
            self.stats["calls"] += 1
            req_rows.append({
                "wait_ms": 0.0, "e2e_ms": e2e_ms, "psdb_viol": viol,
                "batch_size": 1, "service_type": req["service_type"],
                "priority": req["priority"],
            })
            return

        batch = None
        async with self._lock:
            req["arrival_ts"] = time.time()
            self.buffer.append(req)
            tightest_s    = max(0.002,
                self._psdb_residual_ms(req["psdb_ms_target"],
                                       req["service_type"]) / 1000.0)
            b_max         = self._b_max()
            oldest_wait_s = time.time() - self.buffer[0]["arrival_ts"]
            should_flush  = (
                any(r["priority"] == "high" for r in self.buffer)
                or oldest_wait_s >= tightest_s
                or len(self.buffer) >= b_max
            )
            if should_flush:
                batch       = self.buffer
                self.buffer = []

        if batch:
            await self._cna_flush(self._get_window(req), batch,
                                   req_rows, batch_rows)

    async def _cna_flush(self, window_s, batch, req_rows, batch_rows):
        flush_start = time.time()
        nef_resp    = await self.nef.call(len(batch), False)
        nef_lat_ms  = float(nef_resp["nef_lat_ms"])
        self.stats["calls"] += 1
        viols = []
        for r in batch:
            w_ms = (flush_start - r.get("arrival_ts", flush_start)) * 1000.0
            e2e  = w_ms + nef_lat_ms * SERVICE_NEF_FACTOR[r["service_type"]]
            viol = 1 if e2e > r["psdb_ms_target"] else 0
            viols.append(viol)
            req_rows.append({
                "wait_ms": w_ms, "e2e_ms": e2e, "psdb_viol": viol,
                "batch_size": len(batch),
                "service_type": r["service_type"],
                "priority":     r["priority"],
            })
        self.recent_viol_rate = (0.9 * self.recent_viol_rate
                                 + 0.1 * float(np.mean(viols)))
        if batch_rows is not None:
            batch_rows.append({"batch_size": len(batch),
                                "nef_lat_ms": nef_lat_ms})


# =============================================================================
# make_req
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
        "load_history":   float(np.clip(
            np.random.normal(0.6 + (0.15 if is_stress else 0.0), 0.15),
            0.0, 1.0)),
        "burst_flag":     int(random.random() < (0.30 if is_stress else 0.15)),
        "n_ues_norm":     round(n_ues / 500.0, 4),
        "req_rate":       5.0 if is_stress else 1.0,
        "nef_load_est":   round(nef_load, 4),
        "priority_score": PRIORITY_SCORE[prio],
    }


# =============================================================================
# simulate_ue_sota — [FIX-4] dispatch unifié .process()
# =============================================================================
async def simulate_ue_sota(ue_id, scenario, mode_obj,
                           req_rows, batch_rows, sem):
    async with sem:
        t0 = time.time()
        while time.time() - t0 < scenario["duration_s"]:
            req = make_req(
                ue_id, scenario["n_ues"],
                scenario["load_profile"],
                scenario["psdb_profile"],
                mode_obj.nef.get_load_estimate(),
            )
            # [FIX-4] Tous les objets ont .process() — dispatch unique
            await mode_obj.process(req, req_rows, batch_rows)
            await asyncio.sleep(
                random.uniform(0.16, 0.24)
                if scenario["load_profile"] == "stress"
                else random.uniform(0.8, 1.2)
            )


# =============================================================================
# run_scenario_sota
# =============================================================================
async def run_scenario_sota(scenario, mode_name, model):
    nef         = NEFSimulator(scenario["nef_profile"], seed=42)
    req_rows:   List[Dict] = []
    batch_rows: List[Dict] = []

    # Taux Token Bucket calibré : 1 flush / 5 requêtes en moyenne
    tb_rate = (scenario["n_ues"]
               * (5.0 if scenario["load_profile"] == "stress" else 1.0)) / 5.0

    MODE_MAP = {
        "raw_baseline": (RawBaseline,       {"nef": nef},
                         "B0 — No aggregation"),
        "token_bucket": (TokenBucketBuffer, {"nef": nef,
                                             "rate_per_sec": tb_rate,
                                             "burst_size": 5},
                         "B1 — Token Bucket (RFC 2697)"),
        "red_aqm":      (REDAQMBuffer,      {"nef": nef, "min_th_ratio": 0.4,
                                             "max_th_ratio": 0.9, "max_p": 0.5},
                         "B2 — RED-AQM (Floyd 1993)"),
        "pie_aqm":      (PIEAQMBuffer,      {"nef": nef, "target_delay_ms": 15.0,
                                             "alpha": 0.125, "beta": 1.25},
                         "B3 — PIE-AQM (RFC 8033)"),
        "fixed_window": (FixedWindowBuffer, {"nef": nef, "window_ms": 10.0},
                         "B4 — Fixed Window 10ms"),
        "cna_dynamic":  (CNADynamicBuffer,  {"model": model, "nef": nef},
                         "CNA ★ — Our Approach"),
    }

    cls, kwargs, ref_label = MODE_MAP[mode_name]
    mode_obj = cls(**kwargs)

    sem   = asyncio.Semaphore(50)
    tasks = [
        asyncio.create_task(simulate_ue_sota(
            i + 1, scenario, mode_obj, req_rows, batch_rows, sem,
        ))
        for i in range(scenario["n_ues"])
    ]
    await asyncio.gather(*tasks)

    # [FIX-3] Flush résiduel unifié via mixin
    await mode_obj.flush_residual(req_rows, batch_rows)

    df_req = pd.DataFrame(req_rows)
    if len(df_req) == 0:
        return None

    n_req   = len(df_req)
    n_calls = nef.stats["calls"]
    mean_b  = (float(pd.DataFrame(batch_rows)["batch_size"].mean())
               if batch_rows else 1.0)
    sig_red = (1 - n_calls / n_req) * 100 if n_req > 0 else 0.0
    bypass_cnt = getattr(mode_obj, "stats", {}).get("bypass_count", 0)

    return {
        "scenario_id":         scenario["id"],
        "scenario_name":       scenario["name"],
        "nef_profile":         scenario["nef_profile"],
        "psdb_profile":        scenario["psdb_profile"],
        "mode":                mode_name,
        "ref_label":           ref_label,
        "total_requests":      n_req,
        "nef_calls":           n_calls,
        "mean_batch":          round(mean_b, 3),
        "signaling_reduction": round(sig_red, 2),
        "p50_e2e_ms":          round(float(df_req["e2e_ms"].quantile(0.50)), 2),
        "p95_e2e_ms":          round(float(df_req["e2e_ms"].quantile(0.95)), 2),
        "p99_e2e_ms":          round(float(df_req["e2e_ms"].quantile(0.99)), 2),
        "mean_wait_ms":        round(float(df_req["wait_ms"].mean()), 2),
        "psdb_viol_pct":       round(float(df_req["psdb_viol"].mean() * 100), 2),
        "bypass_pct":          round(bypass_cnt / max(1, n_req) * 100, 2),
    }


# =============================================================================
# VISUALISATION
# =============================================================================
def plot_sota_comparison(df: pd.DataFrame):
    modes = ["raw_baseline", "token_bucket", "red_aqm",
             "pie_aqm", "fixed_window", "cna_dynamic"]
    labels = {
        "raw_baseline": "B0 — Raw",
        "token_bucket": "B1 — Token Bucket\n(RFC 2697)",
        "red_aqm":      "B2 — RED-AQM\n(Floyd 1993)",
        "pie_aqm":      "B3 — PIE-AQM\n(RFC 8033)",
        "fixed_window": "B4 — Fixed\nWindow",
        "cna_dynamic":  "CNA ★\n(Our Approach)",
    }
    colors = {
        "raw_baseline": "#AAAAAA",
        "token_bucket": "#E07070",
        "red_aqm":      "#E0A070",
        "pie_aqm":      "#D4C070",
        "fixed_window": "#FF9F00",
        "cna_dynamic":  "#2ECC71",
    }

    scenarios = list(df["scenario_id"].unique())
    sc_names  = [df[df["scenario_id"]==s]["scenario_name"].iloc[0]
                 for s in scenarios]
    x         = np.arange(len(scenarios))
    bar_width = 0.13
    n_modes   = len(modes)
    offsets   = np.linspace(-(n_modes-1)/2 * bar_width,
                             (n_modes-1)/2 * bar_width, n_modes)

    fig, axs = plt.subplots(2, 2, figsize=(22, 13))
    fig.suptitle(
        f"CNA vs State-of-the-Art — XR/VR/AR Signaling Management "
        f"({SCRIPT_VERSION})\n"
        "B0:Raw | B1:Token Bucket (RFC 2697) | B2:RED-AQM (Floyd 1993) | "
        "B3:PIE-AQM (RFC 8033) | B4:Fixed Window | CNA★:Our Approach",
        fontsize=12, fontweight="bold",
    )

    def grouped_bars(ax, metric, ylabel, title,
                     hline=None, hline_label=None,
                     hline_color="red", fmt=".1f"):
        all_vals = []
        vals_by_mode = {}
        for mode in modes:
            vals = [
                float(df[(df["scenario_id"]==s) & (df["mode"]==mode)
                         ][metric].values[0])
                if len(df[(df["scenario_id"]==s) & (df["mode"]==mode)]) > 0
                else 0.0
                for s in scenarios
            ]
            vals_by_mode[mode] = vals
            all_vals.extend(vals)

        top = max(all_vals) if all_vals else 1.0
        ax.set_ylim(0, top * 1.25)

        for mode, off in zip(modes, offsets):
            vals  = vals_by_mode[mode]
            hatch = "///" if mode == "cna_dynamic" else None
            lw    = 2.0   if mode == "cna_dynamic" else 0.8
            ec    = "black" if mode == "cna_dynamic" else "white"
            bars  = ax.bar(x + off, vals, bar_width,
                           label=labels[mode], color=colors[mode],
                           edgecolor=ec, linewidth=lw,
                           hatch=hatch, zorder=3)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + top * 0.01,
                        f"{val:{fmt}}", ha="center", va="bottom",
                        fontsize=5.5, rotation=45,
                        fontweight="bold" if mode == "cna_dynamic" else "normal")

        if hline is not None:
            ax.axhline(hline, color=hline_color, ls="--",
                       lw=1.5, alpha=0.9, label=hline_label, zorder=4)
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{sid}\n{sn}"
                            for sid, sn in zip(scenarios, sc_names)],
                           fontsize=9)
        ax.legend(fontsize=7, loc="upper left", ncol=2)
        ax.grid(axis="y", alpha=0.3, zorder=0)

    grouped_bars(axs[0, 0], "signaling_reduction",
                 "Reduction (%)", "① Signaling Reduction",
                 hline=70, hline_label="70% target", hline_color="green")
    grouped_bars(axs[0, 1], "psdb_viol_pct",
                 "Violation (%)", "② PSDB Violation Rate",
                 hline=5.0, hline_label="5% SLA limit", hline_color="red")
    grouped_bars(axs[1, 0], "p95_e2e_ms",
                 "Latency (ms)", "③ p95 E2E Latency")
    grouped_bars(axs[1, 1], "mean_batch",
                 "Mean Batch Size", "④ Mean Batch Size per NEF Call",
                 hline=1.0, hline_label="No agg (b=1)",
                 hline_color="gray", fmt=".2f")

    plt.tight_layout()
    out = BASE_DIR / "sota_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Visualisation → {out}")

    # Tableau console
    print("\n" + "=" * 108)
    print(f"  {'Scenario':<18} {'Method':<32} {'SigRed%':>7} "
          f"{'Batch':>6} {'p95ms':>7} {'p99ms':>7} {'Viol%':>6} {'Bypass%':>8}")
    print("=" * 108)
    for _, row in df.sort_values(["scenario_id", "mode"]).iterrows():
        star = " ★" if row["mode"] == "cna_dynamic" else "  "
        print(f"  {star}{row['scenario_id']+' '+row['scenario_name']:<18} "
              f"{row['ref_label']:<32} "
              f"{row['signaling_reduction']:>7.1f} "
              f"{row['mean_batch']:>6.2f} "
              f"{row['p95_e2e_ms']:>7.1f} "
              f"{row['p99_e2e_ms']:>7.1f} "
              f"{row['psdb_viol_pct']:>6.1f} "
              f"{row.get('bypass_pct', 0.0):>8.1f}")
    print("=" * 108)


# =============================================================================
# MAIN
# =============================================================================
async def main():
    print(f"[sota_comparison] version={SCRIPT_VERSION}")
    print(f"  Scénarios : {len(SCENARIOS)} | Modes : {len(MODES)}")
    print(f"  Total runs : {len(SCENARIOS) * len(MODES)}")
    print(f"  [FIX] Interface unifiée .process() — AttributeError résolu")
    print(f"  [FIX] PSDB mixed qos_boost = 50ms | bypass threshold = 15ms\n")

    model      = None
    model_path = BASE_DIR / "nef_batch_predictor" / "nef_batch_model.cbm"
    if model_path.exists() and CatBoostRegressor is not None:
        model = CatBoostRegressor()
        model.load_model(str(model_path))
        print(f"  [CatBoost] Modèle chargé\n")
    else:
        print("  [WARN] Fallback heuristique\n")

    results = []
    for sc in SCENARIOS:
        for mode in MODES:
            print(f"  {sc['id']} {sc['name']:<15} | {mode:<15}",
                  end="", flush=True)
            t0  = time.time()
            row = await run_scenario_sota(sc, mode, model)
            if row:
                results.append(row)
                print(f" → sig={row['signaling_reduction']:5.1f}% "
                      f"viol={row['psdb_viol_pct']:4.1f}% "
                      f"p95={row['p95_e2e_ms']:6.1f}ms "
                      f"[{time.time()-t0:.1f}s]")
            else:
                print(" → SKIP (no data)")

    df = pd.DataFrame(results)
    out_csv = BASE_DIR / "sota_comparison_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n  CSV → {out_csv}")
    plot_sota_comparison(df)


if __name__ == "__main__":
    asyncio.run(main())
