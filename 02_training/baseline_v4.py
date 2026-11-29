"""Final v4 training: LightGBM ensemble, calibration, spatial CV, large-fire, triage."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, precision_recall_curve
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "artifacts_v4"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA / "starter_v4.csv", low_memory=False, parse_dates=["date"])

NUM = [
    "cell_lat","cell_lon","year","month","doy","week","is_weekend",
    "n_fire_7d","n_fire_14d","n_fire_30d","n_fire_365d","days_since_fire_10km","cell_fire_count_prev",
    "les_fire_count_prev","les_large_rate_prev","isdm_all_1d","isdm_all_3d","isdm_all_7d","isdm_cand_7d",
    "isdm_tech_7d","isdm_nf_7d","isdm_dist_7d","weather_dist_km","temperature_2m_mean",
    "relative_humidity_2m_mean","wind_ms","precipitation_sum","soil_moisture_0_to_7cm_mean","vpd_kpa",
    "precip_3d","precip_7d","dry_days_7d","tmax_3d","rhmin_3d","windmax_3d","days_since_rain","elevation",
    "nesterov","kpo_class","precip_14d","precip_30d","tmax_7d","vpd_max_7d","rhmin_7d","windmax_7d",
    "soil_anom_7d","dry_days_14d","wind_dir_sin","wind_dir_cos",
    "fire_5km_1d","fire_5km_3d","fire_10km_3d","fire_20km_3d","fire_5km_7d","fire_10km_7d","fire_20km_7d",
    "fire_10km_365d","prev_fire_dist_km","prev_large_10km_365d",
    "isdm_5km_1d","isdm_5km_3d","isdm_10km_1d","isdm_10km_3d","isdm_20km_3d","isdm_20km_7d",
    "isdm_cand_10km_7d","isdm_tech_10km_7d","isdm_nf_10km_7d","isdm_10km_14d","isdm_prev_dist_km",
    "settlement_distance_near",
    # v3 batch
    "cell_fire_1d", "cell_fire_3d", "cell_fire_7d", "cell_fire_30d", "cell_fire_1y_prev",
    "days_since_cell_fire", "neighbor_fire_1d", "neighbor_fire_3d", "neighbor_fire_7d",
    "fire_prev_dist_1d", "fire_prev_dist_3d", "fire_prev_dist_14d",
    "region_fire_1d", "region_fire_3d", "region_fire_7d", "region_fire_14d",
    "region_fire_1d_ratio", "region_fire_7d_ratio",
    "cell_hist_fire_count_pre2021", "cell_hist_large_count_pre2021", "dist_hist_fire_pre2021",
    "days_since_heavy_rain", "t_anom_clim", "rh_anom_clim", "vpd_anom_clim",
    "soil_anom_clim", "cum_precip_anom", "cum_precip_apr1", "nesterov_pctl",
    "nesterov_x_wind", "vpd_x_wind", "days_since_rain_x_temp", "dryness_deficit",
    "is_public_holiday", "is_may_holiday", "season_day",
    # v4 batch
    "fire_10km_1d", "fire_10km_14d", "fire_20km_14d", "fire_5km_14d",
    "fire_10km_30d", "fire_20km_30d", "days_since_fire_5km", "days_since_fire_20km",
    "fire_prev_dist_30d", "isdm_5km_7d", "isdm_20km_1d", "isdm_20km_14d", "isdm_cand_5km_7d",
    "settlement_dist_mean_10km_pre2021", "settlement_dist_min_10km_pre2021",
    "n_fire_pre2021_10km", "dist_large_fire_pre2021",
    "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2", "cell_fire_count_prev_norm",
    "vpd_max_14d", "rhmin_14d", "tmax_14d", "windmax_14d", "precip_7d_ratio",
]
CAT = ["lesnichestvo_near","aviation_zone_near","forest_purpose_near","species_near","forest_type_near","land_category_near"]
FEATS = NUM + CAT
for c in CAT:
    df[c] = df[c].astype("category")

train = df[df.year <= 2023]; val = df[df.year == 2024]; test = df[df.year == 2025]
print("splits", len(train), len(val), len(test), "features", len(FEATS))

CONFIGS = {
    "A": dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=40, feature_fraction=0.85, bagging_fraction=0.75, lambda_l2=0.0),
    "B": dict(learning_rate=0.02, num_leaves=47, min_data_in_leaf=40, feature_fraction=0.65, bagging_fraction=0.75, lambda_l2=0.0),
    "C": dict(learning_rate=0.04, num_leaves=63, min_data_in_leaf=80, feature_fraction=0.8, bagging_fraction=0.8, lambda_l2=0.0),
}
SEEDS = (42, 7, 2024)
BASE_PARAMS = dict(objective="binary", bagging_freq=1, verbose=-1, n_estimators=2500,
                   early_stopping_rounds=120, metric="average_precision", n_jobs=4)


def metrics(y, p, area, name):
    y = np.asarray(y); p = np.asarray(p); area = np.asarray(area)
    order = np.argsort(-p); yy = y[order]; aa = area[order]
    out = {"name": name, "n": int(len(y)), "pos": int(y.sum()),
           "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
           "brier": float(brier_score_loss(y, p)), "pr_auc_random": float(y.mean())}
    for q in (1, 5, 10, 20, 30, 50):
        k = max(1, int(len(y) * q / 100))
        out[f"capture_pos_top{q}"] = float(yy[:k].sum() / yy.sum())
        out[f"capture_area_top{q}"] = float(aa[:k].sum() / aa.sum())
    prec, rec, _ = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    bi = int(np.nanargmax(f1))
    out["best_f1"] = float(f1[bi])
    out["precision_at_best"] = float(prec[bi])
    out["recall_at_best"] = float(rec[bi])
    print(name, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}, ensure_ascii=False))
    return out


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum() == 0:
            continue
        total += abs(y[m].mean() - p[m].mean()) * m.sum()
    return float(total / len(y))


# ---------------------------------------------------------------- ensemble
preds_val, preds_test, importances = {}, {}, []
for name, cfg in CONFIGS.items():
    pvs, pts = [], []
    for seed in SEEDS:
        model = lgb.LGBMClassifier(**BASE_PARAMS, **cfg, seed=seed)
        model.fit(train[FEATS], train.label, eval_set=[(val[FEATS], val.label)], categorical_feature=CAT)
        pvs.append(model.predict_proba(val[FEATS])[:, 1])
        pts.append(model.predict_proba(test[FEATS])[:, 1])
        model.booster_.save_model(str(OUT / f"model_{name}_{seed}.txt"))
        importances.append(pd.DataFrame({"feature": FEATS, "gain": model.booster_.feature_importance("gain")}))
        print(name, seed, "iter", model.best_iteration_, "val_pr", round(average_precision_score(val.label, pvs[-1]), 4), flush=True)
    preds_val[name] = np.mean(pvs, axis=0)
    preds_test[name] = np.mean(pts, axis=0)

p_val = np.mean([preds_val[n] for n in CONFIGS], axis=0)
p_test = np.mean([preds_test[n] for n in CONFIGS], axis=0)

results = {
    "test": metrics(test.label.values, p_test, test.area_sum.values, "v4_ensemble_test"),
    "val": metrics(val.label.values, p_val, val.area_sum.values, "v4_ensemble_val"),
}
for name in CONFIGS:
    results[f"{name}_val"] = metrics(val.label.values, preds_val[name], val.area_sum.values, f"v4_{name}_val")
    results[f"{name}_test"] = metrics(test.label.values, preds_test[name], test.area_sum.values, f"v4_{name}_test")

# calibration on validation, evaluated on test (time-forward)
iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(p_val, val.label.values)
p_test_cal = iso.predict(p_test)
results["calibration"] = {
    "brier_raw": float(brier_score_loss(test.label, p_test)),
    "brier_isotonic": float(brier_score_loss(test.label, p_test_cal)),
    "ece_raw": ece(test.label.values, p_test),
    "ece_isotonic": ece(test.label.values, p_test_cal),
    "note": "isotonic fit on 2024 validation; case-control 1:5, so calibrated values refer to sampled prevalence",
}
print("calibration", results["calibration"])

# gains and predictions
pred = test[["cell_x","cell_y","date","label","area_sum","is_large"]].copy()
pred["prob"] = p_test
pred["prob_cal"] = p_test_cal
pred.to_csv(OUT / "test_predictions_2025.csv", index=False)
order = np.argsort(-p_test); yy = test.label.values[order]; aa = test.area_sum.values[order]
gains = pd.DataFrame({"frac_rows": np.arange(1, len(order)+1)/len(order),
                      "cum_pos": np.cumsum(yy)/yy.sum(),
                      "cum_area": np.cumsum(aa)/aa.sum()})
gains.to_csv(OUT / "gains.csv", index=False)
ui_points = [0, 1, 5, 10, 20, 30, 50, 100]
ui = []
for q in ui_points:
    k = min(len(order), max(1, int(len(order) * q / 100)))
    ui.append({"label": f"{q}%", "pos": round(float(yy[:k].sum()/yy.sum()*100), 1),
               "area": round(float(aa[:k].sum()/aa.sum()*100), 1)})
pd.DataFrame(ui).to_csv(OUT / "gains_ui.csv", index=False)

imp = pd.concat(importances).groupby("feature", as_index=False).gain.mean().sort_values("gain", ascending=False)
imp.to_csv(OUT / "importance.csv", index=False)

# reliability curve
bin_edges = np.linspace(0, 1, 11)
rel = []
for i in range(10):
    m = (p_test >= bin_edges[i]) & (p_test < bin_edges[i+1] if i < 9 else p_test <= bin_edges[i+1])
    if m.sum():
        rel.append({"bin": f"{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}", "n": int(m.sum()),
                    "pred": float(p_test[m].mean()), "fact": float(test.label.values[m].mean())})
(OUT / "reliability.json").write_text(json.dumps(rel, ensure_ascii=False, indent=1))

# ---------------------------------------------------------------- spatial CV
cv_df = df[df.year <= 2024].copy()
blocks = (cv_df.cell_x // 100).astype(str) + "_" + (cv_df.cell_y // 100).astype(str)
gkf = GroupKFold(n_splits=5)
cv_rows = []
for fold, (tr_idx, va_idx) in enumerate(gkf.split(cv_df, groups=blocks)):
    tr = cv_df.iloc[tr_idx]; va = cv_df.iloc[va_idx]
    model = lgb.LGBMClassifier(objective="binary", learning_rate=0.03, num_leaves=31,
                               min_data_in_leaf=40, feature_fraction=0.85, bagging_fraction=0.75,
                               bagging_freq=1, n_estimators=300, verbose=-1, seed=42, n_jobs=4)
    model.fit(tr[FEATS], tr.label, categorical_feature=CAT)
    p = model.predict_proba(va[FEATS])[:, 1]
    row = {"fold": fold, "n": len(va), "pos": int(va.label.sum()),
           "pr_auc": float(average_precision_score(va.label, p)),
           "roc_auc": float(roc_auc_score(va.label, p))}
    cv_rows.append(row)
    print("spatial fold", row, flush=True)
results["spatial_cv"] = {
    "folds": cv_rows,
    "mean_pr_auc": float(np.mean([r["pr_auc"] for r in cv_rows])),
    "mean_roc_auc": float(np.mean([r["roc_auc"] for r in cv_rows])),
    "note": "5-fold GroupKFold by 100x100 km blocks on 2021-2024; fixed 300 trees",
}
print("spatial cv", results["spatial_cv"])

# ---------------------------------------------------------------- large-fire / triage
def fit_extra(target_frame, target_col, tag, params):
    tr = target_frame[target_frame.year <= 2023]; va = target_frame[target_frame.year == 2024]; te = target_frame[target_frame.year == 2025]
    m = lgb.LGBMClassifier(**params)
    m.fit(tr[FEATS], tr[target_col], eval_set=[(va[FEATS], va[target_col])],
          eval_metric="average_precision", categorical_feature=CAT)
    pv = m.predict_proba(va[FEATS])[:, 1]; pt = m.predict_proba(te[FEATS])[:, 1]
    res = {"val": metrics(va[target_col].values, pv, va.area_sum.values, f"{tag}_val"),
           "test": metrics(te[target_col].values, pt, te.area_sum.values, f"{tag}_test")}
    m.booster_.save_model(str(OUT / f"model_{tag}.txt"))
    return res

lf_params = dict(objective="binary", learning_rate=0.04, num_leaves=63, min_data_in_leaf=80,
                 feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=42,
                 n_estimators=1500, early_stopping_rounds=100, metric="average_precision", n_jobs=4)
results["large_fire"] = fit_extra(df, "is_large", "large_fire", lf_params)
pos = df[df.label == 1].copy()
triage_params = dict(objective="binary", learning_rate=0.04, num_leaves=31, min_data_in_leaf=40,
                     feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=42,
                     n_estimators=1200, early_stopping_rounds=80, metric="average_precision", n_jobs=4)
results["triage"] = fit_extra(pos, "is_large", "triage", triage_params)

(OUT / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
(OUT / "feature_columns_v4.json").write_text(json.dumps(
    {"features": FEATS, "numeric": NUM, "categorical": CAT,
     "category_levels": {c: [str(x) for x in df[c].cat.categories] for c in CAT}},
    ensure_ascii=False, indent=1))
print("saved artifacts to", OUT)
