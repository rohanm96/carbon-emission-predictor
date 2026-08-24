"""
train_cv.py - K-fold cross-validated model comparison for the Carbon Footprint Estimator.

Replaces the original single 75/25 hold-out split. Two correctness properties:

1. Scaling happens INSIDE each fold via a Pipeline, so the validation fold never
   influences the scaler. A single global fit_transform would leak test-fold
   statistics into training.
2. Every model sees identical folds (same KFold object), so the comparison is
   paired - which lets us run a significance test on the per-fold differences
   instead of eyeballing a single number.

Features are built from the RAW csv via carbon_predictor.features, so this
script and the production pipeline share one encoding contract.
"""
from pathlib import Path
import sys

import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost.sklearn import XGBRegressor
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from carbon_predictor import features  # noqa: E402

DATA = ROOT / "data" / "raw" / "Carbon Emission.csv"
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)
N_SPLITS = 10
SEED = 0

X, y = features.load_raw(str(DATA))
print(f"data: {X.shape[0]} rows x {X.shape[1]} features")

models = {
    "Linear Regression":        LinearRegression(),
    "Decision Tree":            DecisionTreeRegressor(random_state=SEED, max_leaf_nodes=372),
    "Random Forest":            RandomForestRegressor(n_estimators=1000, random_state=SEED, n_jobs=-1),
    "SVR (linear)":             SVR(kernel="linear"),
    "XGBoost":                  XGBRegressor(max_depth=4, random_state=SEED),
    "CatBoost":                 CatBoostRegressor(verbose=False, random_seed=SEED),
}

cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
scoring = {"mae": "neg_mean_absolute_error",
           "rmse": "neg_root_mean_squared_error",
           "r2": "r2"}

rows, fold_mae = [], {}
for name, est in models.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("model", est)])
    res = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=1, return_train_score=False)
    mae = -res["test_mae"]; rmse = -res["test_rmse"]; r2 = res["test_r2"]
    fold_mae[name] = mae
    rows.append({
        "model": name,
        "MAE_mean": mae.mean(), "MAE_std": mae.std(ddof=1),
        "RMSE_mean": rmse.mean(), "RMSE_std": rmse.std(ddof=1),
        "R2_mean": r2.mean(), "R2_std": r2.std(ddof=1),
        "fit_time_s": res["fit_time"].mean(),
    })
    print(f"  {name:<20} MAE {mae.mean():7.2f} +/- {mae.std(ddof=1):5.2f}   "
          f"RMSE {rmse.mean():7.2f}   R2 {r2.mean():.4f}")

tab = pd.DataFrame(rows).sort_values("MAE_mean").reset_index(drop=True)
tab.to_csv(OUT / "cv_model_comparison.csv", index=False)

# paired significance test: winner vs runner-up on the same folds
best, second = tab.loc[0, "model"], tab.loc[1, "model"]
d = fold_mae[second] - fold_mae[best]          # positive => best is better
t_stat, t_p = stats.ttest_rel(fold_mae[second], fold_mae[best])
w_stat, w_p = stats.wilcoxon(fold_mae[second], fold_mae[best])
ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))

lines = []
lines.append(f"{N_SPLITS}-FOLD CROSS-VALIDATED MODEL COMPARISON  (shuffle=True, seed={SEED})")
lines.append(f"data: {X.shape[0]} rows x {X.shape[1]} features   |   scaling fitted inside each fold")
lines.append("")
lines.append("{:<20} {:>16} {:>16} {:>16} {:>9}".format("model","MAE (mean+/-sd)","RMSE (mean+/-sd)","R2 (mean+/-sd)","fit s"))
lines.append("-"*82)
for _, r in tab.iterrows():
    lines.append("{:<20} {:>7.2f} +/-{:5.2f} {:>8.2f} +/-{:5.2f} {:>9.4f} +/-{:.4f} {:>9.1f}".format(
        r["model"], r["MAE_mean"], r["MAE_std"], r["RMSE_mean"], r["RMSE_std"],
        r["R2_mean"], r["R2_std"], r["fit_time_s"]))
lines.append("")
lines.append(f"PAIRED TEST  {best} (best) vs {second} (runner-up), n={N_SPLITS} folds")
lines.append(f"  mean MAE advantage : {d.mean():.3f}")
lines.append(f"  95% CI             : [{ci[0]:.3f}, {ci[1]:.3f}]")
lines.append(f"  paired t-test      : t={t_stat:.3f}, p={t_p:.5f}")
lines.append(f"  Wilcoxon           : W={w_stat:.1f}, p={w_p:.5f}")
lines.append(f"  verdict            : {'SIGNIFICANT at 0.05' if t_p < 0.05 else 'NOT significant at 0.05'}")

txt = "\n".join(lines)
(OUT / "cv_results.txt").write_text(txt, encoding="utf-8")
print("\n" + txt)
