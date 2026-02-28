#!/usr/bin/env python3
"""
train_catboost.py — CatBoostRegressor NEF Window Predictor
Version 2026-02-25_v3_corrected

FIXES vs v2 :
  [1] iterations : 800 → 1200 (modèle n'avait pas convergé, best_iter=799/800)
  [2] early_stopping_rounds : 50 → 80 (laisser plus de marge à la convergence)
  [3] min_data_in_leaf : 20 → 10 (meilleure capture des patterns rares)
  [4] feature_names dans Pool : nommage explicite pour importance lisible
  [5] Corrélation features vs target affichée avant entraînement
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
# =============================================================================
MODEL_NAME   = "nef_batch_predictor"
TARGET_COL   = "optimal_window_ms"
FEATURE_COLS = [
    "load_history",      # EMA charge historique UE   (0–1)  [FIX 1]
    "psdb_ms_target",    # budget PSDB du service     (ms)
    "burst_flag",        # indicateur burst           (0/1)
    "n_ues_norm",        # n_ues / 500.0
    "req_rate",          # 1.0=nominal / 5.0=stress
    "nef_load_est",      # charge NEF temps réel      (0–1)
    "priority_score",    # 1=low / 2=med / 3=high
    "recent_viol_rate",  # EMA violations récentes    (0–1)  [FIX 2]
]

print("=" * 70)
print("  CatBoost NEF Window Predictor — Training (v3 corrigé)")
print("=" * 70)

# =============================================================================
# 1. LOAD DATA
# =============================================================================
CSV_PATH = Path("xr_qos_requests.csv")
if not CSV_PATH.exists():
    raise FileNotFoundError(
        "\n[ERREUR] xr_qos_requests.csv introuvable.\n"
        "  → Lance d'abord : python data_generator.py"
    )

df = pd.read_csv(CSV_PATH)
df = df.drop(columns=[c for c in df.columns if c.startswith("_")], errors="ignore")

required = set(FEATURE_COLS + [TARGET_COL])
missing  = required - set(df.columns)
if missing:
    raise ValueError(
        f"\n[ERREUR] Colonnes manquantes : {missing}\n"
        f"  → Supprime xr_qos_requests.csv et relance data_generator.py v3"
    )

print(f"\nDataset : {len(df)} samples | {len(FEATURE_COLS)} features → {TARGET_COL}")
print("\nDistribution target :")
print(df[TARGET_COL].describe().round(2))

# [FIX 5] Afficher les corrélations avant entraînement
print("\nCorrélations features → target (doit inclure load_history ≠ 0) :")
corrs = df[FEATURE_COLS].corrwith(df[TARGET_COL]).sort_values(ascending=False)
for feat, corr in corrs.items():
    bar = "█" * int(abs(corr) * 20)
    sign = "+" if corr >= 0 else "-"
    print(f"  {feat:<22} {sign}{abs(corr):.3f}  {bar}")

X = df[FEATURE_COLS].values
y = df[TARGET_COL].values

# Split séquentiel (préserve la temporalité des bursts EMA)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, shuffle=False, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, shuffle=False, random_state=42
)
print(f"\nSplits : train={len(X_train)} | val={len(X_val)} | test={len(X_test)}")

# =============================================================================
# 2. ENTRAÎNEMENT CATBOOST
# =============================================================================
try:
    import subprocess
    gpu_ok = subprocess.run(
        ["nvidia-smi"], capture_output=True, timeout=5
    ).returncode == 0
except Exception:
    gpu_ok = False
task_type = "GPU" if gpu_ok else "CPU"
print(f"\nDevice : {task_type}")

params = dict(
    iterations            = 2000,   # [FIX 1] 800 → 1200 (was best_iter=799/800)
    learning_rate         = 0.04,
    depth                 = 7,
    l2_leaf_reg           = 3,
    min_data_in_leaf      = 10,     # [FIX 3] 20 → 10 (patterns rares mieux capturés)
    random_seed           = 42,
    verbose               = 200,
    early_stopping_rounds = 100,     # [FIX 2] 50 → 80 (plus de marge convergence)
    loss_function         = "RMSE",
    eval_metric           = "MAE",
    task_type             = task_type,
)
if gpu_ok:
    params["devices"] = "0"

model = CatBoostRegressor(**params)
model.fit(
    Pool(X_train, y_train, feature_names=FEATURE_COLS),  # [FIX 4]
    eval_set=Pool(X_val, y_val, feature_names=FEATURE_COLS),
)

# =============================================================================
# 3. MÉTRIQUES
# =============================================================================
def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

splits = {
    "train": (X_train, y_train),
    "val":   (X_val,   y_val),
    "test":  (X_test,  y_test),
}
preds = {s: model.predict(X) for s, (X, _) in splits.items()}

metrics = {}
for s, (_, y_true) in splits.items():
    metrics[f"{s}_mae"]  = mean_absolute_error(y_true, preds[s])
    metrics[f"{s}_rmse"] = rmse(y_true, preds[s])
    metrics[f"{s}_r2"]   = r2_score(y_true, preds[s])
metrics["feature_importance"] = dict(
    zip(FEATURE_COLS, model.get_feature_importance())
)

print("\n MÉTRIQUES :")
print(f"  Train  MAE={metrics['train_mae']:.3f} ms | RMSE={metrics['train_rmse']:.3f} | R²={metrics['train_r2']:.4f}")
print(f"  Val    MAE={metrics['val_mae']:.3f} ms   | RMSE={metrics['val_rmse']:.3f}   | R²={metrics['val_r2']:.4f}")
print(f"  Test   MAE={metrics['test_mae']:.3f} ms  | RMSE={metrics['test_rmse']:.3f}  | R²={metrics['test_r2']:.4f}")
print(f"  Best iteration : {model.best_iteration_} / {params['iterations']}")

# Overfitting check
gap = metrics["val_mae"] - metrics["train_mae"]
print(f"  Overfitting gap (val-train MAE) : {gap:.3f} ms "
      f"{' OK' if gap < 0.5 else '  Modéré' if gap < 1.5 else ' Élevé'}")

print("\n Feature Importance :")
for f, imp in sorted(metrics["feature_importance"].items(), key=lambda x: -x[1]):
    bar = "█" * int(imp / 3)
    flag = " ← [was 0%!]" if f == "load_history" else \
           " ← [feedback]" if f == "recent_viol_rate" else ""
    print(f"  {f:<22} {imp:5.1f}%  {bar}{flag}")

# =============================================================================
# 4. VISUALISATIONS
# =============================================================================
fig, axs = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle(
    "CatBoost NEF Window Predictor — Training Results (v3 corrigé)\n"
    f"Test MAE={metrics['test_mae']:.2f} ms | R²={metrics['test_r2']:.4f} | "
    f"Best iter={model.best_iteration_}/{params['iterations']}",
    fontsize=13, fontweight="bold",
)

# A. Prédit vs Réel
ax = axs[0, 0]
ax.scatter(y_test, preds["test"], alpha=0.4, s=12,
           color="steelblue", label="Test points")
mn = min(y_test.min(), preds["test"].min())
mx = max(y_test.max(), preds["test"].max())
ax.plot([mn, mx], [mn, mx], "r--", lw=2, label="Idéal")
ax.set_xlabel("Vrai optimal_window_ms (ms)")
ax.set_ylabel("Prédit optimal_window_ms (ms)")
ax.set_title(f"Prédit vs Réel — Test Set\n"
             f"MAE={metrics['test_mae']:.2f} ms | R²={metrics['test_r2']:.4f}")
ax.legend(); ax.grid(True, alpha=0.3)

# B. Feature Importance
ax = axs[0, 1]
feat_imp = pd.Series(metrics["feature_importance"]).sort_values()
colors = []
for feat, val in feat_imp.items():
    if val == feat_imp.max():
        colors.append("#d62728")    # rouge = top feature
    elif feat == "recent_viol_rate":
        colors.append("#2ca02c")    # vert = boucle feedback
    elif feat == "load_history":
        colors.append("#ff7f0e")    # orange = feature corrigée
    else:
        colors.append("#1f77b4")
feat_imp.plot(kind="barh", ax=ax, color=colors)
for i, (idx, val) in enumerate(feat_imp.items()):
    ax.text(val + 0.3, i, f"{val:.1f}%", va="center", fontsize=8)
ax.set_title("Feature Importance\n(rouge=top | orange=load_hist fixed | vert=viol_rate)")
ax.set_xlabel("Importance %"); ax.grid(True, alpha=0.3, axis="x")

# C. Distribution des erreurs
ax = axs[1, 0]
errors = y_test - preds["test"]
sns.histplot(errors, kde=True, bins=40, ax=ax, color="orange", alpha=0.7)
p95_abs = np.percentile(np.abs(errors), 95)
ax.axvline(errors.mean(), color="r", ls="--", lw=2,
           label=f"Moyenne: {errors.mean():+.2f} ms")
ax.axvline(0, color="g", ls=":", lw=2, label="Zéro erreur")
ax.axvline( p95_abs, color="purple", ls="-.", lw=1.5,
            label=f"|err| p95: {p95_abs:.2f} ms")
ax.axvline(-p95_abs, color="purple", ls="-.", lw=1.5)
ax.set_title("Distribution Erreurs de Prédiction (ms)")
ax.set_xlabel("Erreur (ms)"); ax.legend(); ax.grid(True, alpha=0.3)

# D. Learning Curves
ax = axs[1, 1]
er = getattr(model, "evals_result_", {})
if "learn" in er:
    mk        = "MAE" if "MAE" in er["learn"] else "RMSE"
    tr_curve  = er["learn"][mk]
    val_curve = er["validation"][mk]
    ax.plot(tr_curve,  label=f"Train {mk}", linewidth=2, color="#1f77b4")
    ax.plot(val_curve, label=f"Val {mk}",   linewidth=2, color="#d62728")
    best = model.best_iteration_
    ax.axvline(best, color="g", ls="--", lw=1.5, label=f"Best iter: {best}")
    ax.set_title(f"Learning Curves ({mk})\n"
                 f"Best iter={best}/{params['iterations']} "
                 f"{' convergé' if best < params['iterations'] - 50 else '⚠️ limite atteinte'}")
    ax.set_xlabel("Iteration"); ax.set_ylabel(f"{mk} (ms)")
    ax.legend(); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("train_results.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nViz → train_results.png")

# =============================================================================
# 5. SAUVEGARDE
# =============================================================================
Path(MODEL_NAME).mkdir(exist_ok=True)
model.save_model(f"{MODEL_NAME}/nef_batch_model.cbm")

metadata = {
    "metrics":         metrics,
    "feature_cols":    FEATURE_COLS,
    "target_col":      TARGET_COL,
    "model_params":    model.get_params(),
    "best_iteration":  model.best_iteration_,
    "window_range_ms": [2.0, 50.0],
    "n_samples_train": len(X_train),
    "dataset_size":    len(df),
    "version":         "2026-02-25_v3_corrected",
}
joblib.dump(metadata, f"{MODEL_NAME}/metadata.joblib")

with open(f"{MODEL_NAME}/metrics.txt", "w") as f:
    f.write("NEF Window Predictor — Metrics (v3 corrigé)\n")
    f.write("=" * 40 + "\n")
    f.write(f"Target   : {TARGET_COL}\n")
    f.write(f"Features : {FEATURE_COLS}\n\n")
    for k, v in metrics.items():
        if isinstance(v, dict):
            f.write(f"{k}:\n")
            for feat, imp in sorted(v.items(), key=lambda x: -x[1]):
                f.write(f"  {feat}: {imp:.1f}%\n")
        else:
            f.write(f"{k}: {v:.4f}\n")
    f.write(f"\nBest Iteration : {model.best_iteration_} / {params['iterations']}\n")
    f.write(f"Task type      : {task_type}\n")
    f.write(f"Overfitting gap: {metrics['val_mae'] - metrics['train_mae']:.3f} ms\n")

print(f"\nSauvegardes :")
print(f"  Modèle    : {MODEL_NAME}/nef_batch_model.cbm")
print(f"  Metadata  : {MODEL_NAME}/metadata.joblib")
print(f"  Métriques : {MODEL_NAME}/metrics.txt")
print(f"  Train viz : train_results.png")
print("\nDone.")
