#!/usr/bin/env python3
"""
train_catboost.py — CatBoost NEF Fraction Predictor
Version 2026-03-03_vFinale

PIPELINE :
  1. python data_gen.py   (bases 0.88/0.68/0.50 — dataset v4)
  2. python train_catboost.py
  3. python benchmark_scenarios.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, r2_score
from catboost import CatBoostRegressor

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
BASE_DIR  = Path("C:/Users/skhalil_37365/Documents/NEF AGG 3")
DATA_PATH = BASE_DIR / "xr_qos_requests.csv"
MODEL_DIR = BASE_DIR / "nef_batch_predictor"
MODEL_DIR.mkdir(exist_ok=True)

TARGET_COL   = "optimal_fraction"
FEATURE_COLS = [
    "load_history", "psdb_ms_target", "burst_flag",
    "n_ues_norm", "req_rate", "nef_load_est",
    "priority_score", "recent_viol_rate",
]

# Seuils de validation — bloque la sauvegarde si non respectés
IMPORTANCE_THRESHOLDS = {
    "psdb_ms_target":   {"max": 10.0},
    "recent_viol_rate": {"min":  1.0},
    "nef_load_est":     {"min":  2.0},
    "load_history":     {"min":  2.0},
}

CATBOOST_PARAMS = dict(
    iterations=4000,
    learning_rate=0.05,
    depth=6,
    loss_function="MAE",
    eval_metric="MAE",
    early_stopping_rounds=200,
    random_seed=42,
    verbose=200,
    thread_count=-1,
)

# ---------------------------------------------------------------------------
# Load + vérification pré-entraînement
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
assert TARGET_COL in df.columns, f"Colonne '{TARGET_COL}' absente — relance data_gen.py"
print(f"Dataset : {len(df)} samples | target = {TARGET_COL}")
print(df[TARGET_COL].describe().round(4))

corr_psdb = df["psdb_ms_target"].corr(df[TARGET_COL])
print(f"\nCorr psdb↔fraction    : {corr_psdb:+.3f}  (attendu < 0.05)")
if abs(corr_psdb) > 0.15:
    print("  ⚠️  psdb encore corrélé — vérifier data_gen.py TARGET_COL")

X = df[FEATURE_COLS].values
y = df[TARGET_COL].values

X_tv,    X_test,  y_tv,    y_test  = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val,   y_train, y_val   = train_test_split(X_tv, y_tv, test_size=0.176, random_state=42)
test_indices = train_test_split(np.arange(len(df)), test_size=0.15, random_state=42)[1]
df_test = df.iloc[test_indices].copy()

print(f"Split : train={len(X_train)}  val={len(X_val)}  test={len(X_test)}")

# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
model = CatBoostRegressor(**CATBOOST_PARAMS)
model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)

y_pred   = model.predict(X_test)
mae_frac = mean_absolute_error(y_test, y_pred)
r2_frac  = r2_score(y_test, y_pred)
print(f"\nTest MAE (fraction) : {mae_frac:.4f}")
print(f"Test R²  (fraction) : {r2_frac:.4f}")

# ---------------------------------------------------------------------------
# Biais systématique en ms
# ---------------------------------------------------------------------------
df_test = df_test.copy()
df_test["pred_fraction"]  = y_pred
df_test["pred_ms_approx"] = df_test["pred_fraction"] * df_test["psdb_ms_target"]
df_test["true_ms"]        = df_test["optimal_window_ms"]
bias_mean_ms = float((df_test["pred_ms_approx"] - df_test["true_ms"]).mean())
bias_std_ms  = float((df_test["pred_ms_approx"] - df_test["true_ms"]).std())
print(f"Biais systématique  : {bias_mean_ms:+.3f} ± {bias_std_ms:.3f} ms")

# ---------------------------------------------------------------------------
# Validation feature importance
# ---------------------------------------------------------------------------
feat_imp = pd.Series(
    model.get_feature_importance(), index=FEATURE_COLS
).sort_values(ascending=False)

print(f"\n{'='*55}")
print("VALIDATION FEATURE IMPORTANCE")
print(f"{'='*55}")
validation_ok = True
for feat, thr in IMPORTANCE_THRESHOLDS.items():
    val    = feat_imp.get(feat, 0.0)
    issues = []
    if "max" in thr and val > thr["max"]:
        issues.append(f"{val:.1f}% > max {thr['max']}%")
    if "min" in thr and val < thr["min"]:
        issues.append(f"{val:.1f}% < min {thr['min']}%")
    mark = "❌" if issues else "✅"
    print(f"  {mark} {feat:<22} : {', '.join(issues) if issues else f'{val:.1f}% OK'}")
    if issues:
        validation_ok = False

print(f"\nFeature importance complète :")
for feat, val in feat_imp.items():
    bar = "█" * int(val / 2)
    print(f"  {feat:<22} {val:5.1f}%  {bar}")

if not validation_ok:
    print(f"\n  ❌ MODÈLE NON SAUVEGARDÉ — corriger data_gen.py et relancer")
    import sys; sys.exit(1)

print("\n  ✅ Validation OK — sauvegarde en cours...")

# ---------------------------------------------------------------------------
# Cross-validation 5-fold
# ---------------------------------------------------------------------------
print("\nCross-validation 5-fold...")
kf         = KFold(n_splits=5, shuffle=True, random_state=42)
cv_maes    = []
best_iters = model.best_iteration_
cv_iters   = max(best_iters + 300, 500)
for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
    m = CatBoostRegressor(**{**CATBOOST_PARAMS, "verbose": 0, "iterations": cv_iters})
    m.fit(X[tr_idx], y[tr_idx], eval_set=(X[val_idx], y[val_idx]), use_best_model=True)
    cv_maes.append(mean_absolute_error(y[val_idx], m.predict(X[val_idx])))
    print(f"  Fold {fold+1}: MAE={cv_maes[-1]:.4f}")
cv_mean = np.mean(cv_maes)
cv_std  = np.std(cv_maes)
print(f"CV MAE : {cv_mean:.4f} ± {cv_std:.4f}")

# ---------------------------------------------------------------------------
# Sauvegarde
# ---------------------------------------------------------------------------
model.save_model(str(MODEL_DIR / "nef_batch_model.cbm"))
joblib.dump({
    "target_col":        TARGET_COL,
    "feature_cols":      FEATURE_COLS,
    "test_mae_frac":     float(mae_frac),
    "test_r2_frac":      float(r2_frac),
    "cv_mae_mean_frac":  float(cv_mean),
    "cv_mae_std_frac":   float(cv_std),
    "bias_mean_ms":      bias_mean_ms,
    "bias_std_ms":       bias_std_ms,
    "best_iteration":    best_iters,
    "n_samples":         len(df),
    "feat_importance":   feat_imp.to_dict(),
    "validation_passed": True,
}, str(MODEL_DIR / "metadata.joblib"))
print(f"\nModèle   → {MODEL_DIR}/nef_batch_model.cbm")
print(f"Metadata → {MODEL_DIR}/metadata.joblib")

# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle(
    f"CatBoost NEF Fraction Predictor — vFinale\n"
    f"Test MAE={mae_frac:.4f} | R²={r2_frac:.4f} | "
    f"CV MAE={cv_mean:.4f}±{cv_std:.4f} | Best iter={best_iters}/4000",
    fontsize=12, fontweight="bold",
)

# 1. Scatter pred vs true
ax = axs[0, 0]
sc = ax.scatter(y_test, y_pred, alpha=0.25, s=6,
                c=df_test["psdb_ms_target"].values, cmap="plasma")
plt.colorbar(sc, ax=ax, label="psdb_ms_target (ms)")
ax.plot([0, 1], [0, 1], "r--", linewidth=1.5, label="Idéal")
ax.set_xlabel("Vrai optimal_fraction")
ax.set_ylabel("Prédit optimal_fraction")
ax.set_title(f"Prédit vs Réel — Test Set\nMAE={mae_frac:.4f} | R²={r2_frac:.4f}\n"
             "(gradient psdb uniforme = décorrélation OK ✅)")
ax.legend(); ax.grid(alpha=0.3)

# 2. Feature importance
ax = axs[0, 1]
colors = []
for feat in feat_imp.index[::-1]:
    if feat == "psdb_ms_target":    colors.append("#aec7e8")
    elif feat == "priority_score":  colors.append("#d62728")
    elif "load" in feat:            colors.append("#ff7f0e")
    elif "viol" in feat:            colors.append("#2ca02c")
    else:                           colors.append("#1f77b4")
ax.barh(feat_imp.index[::-1], feat_imp.values[::-1], color=colors)
for i, v in enumerate(feat_imp.values[::-1]):
    ax.text(v + 0.2, i, f"{v:.1f}%", va="center", fontsize=9)
ax.set_title("Feature Importance — rouge=priority | orange=load | vert=viol | gris=psdb")
ax.set_xlabel("Importance %"); ax.grid(alpha=0.3, axis="x")

# 3. Distribution erreurs
errors = y_pred - y_test
ax = axs[1, 0]
ax.hist(errors, bins=60, color="goldenrod", alpha=0.85, edgecolor="white")
ax.axvline(np.mean(errors), color="red",    linestyle="--", label=f"Biais: {np.mean(errors):+.4f}")
ax.axvline(0,               color="green",  linestyle=":",  label="Zéro erreur")
p95 = np.percentile(np.abs(errors), 95)
ax.axvline( p95, color="purple", linestyle="-.", label=f"|err| p95: {p95:.4f}")
ax.axvline(-p95, color="purple", linestyle="-.")
ax.set_title(f"Distribution Erreurs (fraction)\n"
             f"Biais {np.mean(errors):+.4f} | Biais ms ≈ {bias_mean_ms:+.2f} ms")
ax.set_xlabel("Erreur (fraction)"); ax.set_ylabel("Count")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# 4. Learning curves
evals = model.get_evals_result()
ax = axs[1, 1]
ax.plot(evals["learn"]["MAE"],      label="Train MAE", color="steelblue", linewidth=1)
ax.plot(evals["validation"]["MAE"], label="Val MAE",   color="crimson",   linewidth=1)
ax.axvline(best_iters, color="green",  linestyle="--", label=f"Best iter: {best_iters}")
ax.axhline(cv_mean,    color="purple", linestyle=":",  label=f"CV MAE: {cv_mean:.4f}±{cv_std:.4f}")
ax.set_title(f"Learning Curves (MAE fraction)\nBest iter={best_iters}/4000")
ax.set_xlabel("Iteration"); ax.set_ylabel("MAE (fraction)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(str(MODEL_DIR / "training_results_vfinale.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"Plot → {MODEL_DIR}/training_results_vfinale.png")
