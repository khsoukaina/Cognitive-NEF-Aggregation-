import asyncio
import numpy as np
import pandas as pd
from pathlib import Path

# ── Import from your main benchmark file ──────────────────────────
from benchmark_scenarios import run_scenario, SCENARIOS  # ← adjust filename if needed
# ──────────────────────────────────────────────────────────────────

# Try to load your CatBoost model (optional — falls back to heuristic if absent)
try:
    from catboost import CatBoostRegressor
    import joblib
    BASE_DIR      = Path("C:/Users/skhalil_37365/Documents/NEF AGG 3")
    model_path    = BASE_DIR / "nef_batch_predictor" / "nef_batch_model.cbm"
    metadata_path = BASE_DIR / "nef_batch_predictor" / "metadata.joblib"
    if model_path.exists():
        model = CatBoostRegressor()
        model.load_model(str(model_path))
        meta            = joblib.load(str(metadata_path)) if metadata_path.exists() else {}
        bias_correction = float(meta.get("bias_mean_ms", 0.0))
        print(f"  CatBoost model loaded | bias={bias_correction:+.3f} ms")
    else:
        model, bias_correction = None, 0.0
        print("   Model not found — heuristic fallback active")
except Exception as e:
    model, bias_correction = None, 0.0
    print(f"   Model load failed ({e}) — heuristic fallback active")

# ── Config ────────────────────────────────────────────────────────
TARGET_SCENARIO_IDS = ["S2", "S4"]   # bypass-sensitive scenarios
PERTURBATION        = 0.20           # ±20%

BASELINE_SNF = {
    "video_dl": 1.0,
    "pose_ul":  0.6,
    "qos_boost": 0.2,
}

# Build all perturbation configs (one class perturbed at a time)
configs = {"baseline": BASELINE_SNF.copy()}
for cls in BASELINE_SNF:
    for label, factor in [(f"{cls} +20%", 1 + PERTURBATION),
                           (f"{cls} -20%", 1 - PERTURBATION)]:
        perturbed       = BASELINE_SNF.copy()
        perturbed[cls]  = round(BASELINE_SNF[cls] * factor, 3)
        configs[label]  = perturbed

# Lookup dict: scenario ID → scenario dict
sc_lookup = {s["id"]: s for s in SCENARIOS}

# ── Async runner ─────────────────────────────────────────────────
async def run_all():
    rows = []
    for config_name, snf in configs.items():
        for sc_id in TARGET_SCENARIO_IDS:
            sc = sc_lookup[sc_id]
            result = await run_scenario(
                scenario           = sc,
                mode               = "agg_dynamic",
                model              = model,
                bias_correction_ms = bias_correction,
                service_nef_factor = snf,            # ← correct param name
            )
            if result:
                rows.append({
                    "Config":              config_name,
                    "video_dl_factor":     snf["video_dl"],
                    "pose_ul_factor":      snf["pose_ul"],
                    "qos_boost_factor":    snf["qos_boost"],
                    "Scenario":            sc_id,
                    "Miss Rate (%)":       result["psdb_viol_pct"],
                    "Sig. Reduction (%)":  result["signaling_reduction"],
                    "Bypass Miss (%)":     result["viol_bypass_pct"],
                    "Buffer Miss (%)":     result["viol_buffered_pct"],
                })
            print(f"  ✓ {config_name:<22} | {sc_id} | "
                  f"viol={result['psdb_viol_pct']:.2f}% | "
                  f"sigRed={result['signaling_reduction']:.1f}%")
    return rows

# ── Main ─────────────────────────────────────────────────────────
rows = asyncio.run(run_all())
df   = pd.DataFrame(rows)

# Compute delta vs baseline
base_vals = df[df["Config"] == "baseline"].set_index("Scenario")[
    ["Miss Rate (%)", "Sig. Reduction (%)"]
]
df["ΔMiss (pp)"] = df.apply(
    lambda r: round(r["Miss Rate (%)"] - base_vals.loc[r["Scenario"], "Miss Rate (%)"], 2),
    axis=1
)
df["ΔSigRed (pp)"] = df.apply(
    lambda r: round(r["Sig. Reduction (%)"] - base_vals.loc[r["Scenario"], "Sig. Reduction (%)"], 2),
    axis=1
)

# ── Print table ───────────────────────────────────────────────────
print("\n" + "=" * 105)
print(f"  {'Config':<22} {'Sc':>3} {'Miss%':>7} {'ΔMiss':>7} {'SigRed%':>8} "
      f"{'ΔSigRed':>8} {'Bypass%':>8} {'Buffer%':>8}")
print("=" * 105)
for _, r in df.sort_values(["Scenario", "Config"]).iterrows():
    marker = "  ◄ BASELINE" if r["Config"] == "baseline" else ""
    print(f"  {r['Config']:<22} {r['Scenario']:>3} "
          f"{r['Miss Rate (%)']:>7.2f} {r['ΔMiss (pp)']:>+7.2f} "
          f"{r['Sig. Reduction (%)']:>8.2f} {r['ΔSigRed (pp)']:>+8.2f} "
          f"{r['Bypass Miss (%)']:>8.2f} {r['Buffer Miss (%)']:>8.2f}{marker}")
print("=" * 105)

df.to_csv("sensitivity_alpha_results.csv", index=False)
print("\n  Saved → sensitivity_alpha_results.csv")