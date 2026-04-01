import asyncio
import pandas as pd
from pathlib import Path
from benchmark_scenarios import run_scenario, SCENARIOS

ALL_SCENARIO_IDS = ["S1", "S2", "S3", "S4", "S5", "S6"]
sc_lookup = {s["id"]: s for s in SCENARIOS}

async def run_noml():
    rows = []
    for sc_id in ALL_SCENARIO_IDS:
        sc = sc_lookup[sc_id]
        # Pass model=None → forces fixed-fraction heuristic (f=0.40)
        result = await run_scenario(
            scenario           = sc,
            mode               = "agg_dynamic",  # same pipeline, no ML
            model              = None,            # ← CANEFA-NOML: no predictor
            bias_correction_ms = 0.0,
        )
        if result:
            rows.append({
                "Scenario":           sc_id,
                "Miss Rate (%)":      result["psdb_viol_pct"],
                "Sig. Reduction (%)": result["signaling_reduction"],
                "Bypass Miss (%)":    result["viol_bypass_pct"],
                "Buffer Miss (%)":    result["viol_buffered_pct"],
            })
            print(f"  NOML | {sc_id} | "
                  f"viol={result['psdb_viol_pct']:.2f}% | "
                  f"sigRed={result['signaling_reduction']:.1f}%")
    return rows

rows = asyncio.run(run_noml())
df = pd.DataFrame(rows)
df.to_csv("canefa_noml_results.csv", index=False)
print(df.to_string(index=False))