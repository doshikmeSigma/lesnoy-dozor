import pandas as pd, numpy as np, json, warnings, time, itertools, random
from pathlib import Path
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE / "data/starter_v3.csv", low_memory=False, parse_dates=["date"])

v2_num = ["cell_lat","cell_lon","year","month","doy","week","is_weekend",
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
     "settlement_distance_near"]
cat = ["lesnichestvo_near","aviation_zone_near","forest_purpose_near","species_near","forest_type_near","land_category_near"]
new_num = [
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
]
feats = v2_num + new_num + cat
for c in cat:
    df[c] = df[c].astype("category")
train = df[df.year <= 2023]; val = df[df.year == 2024]; test = df[df.year == 2025]
ytr, yv, yt = train.label.values, val.label.values, test.label.values

base = dict(objective="binary", learning_rate=0.04, num_leaves=63, min_data_in_leaf=80,
            feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=42,
            n_estimators=2000, early_stopping_rounds=100, metric="average_precision",
            n_jobs=4)

trials = []
# deterministic random search
rng = random.Random(7)
space = {
    "learning_rate": [0.02, 0.03, 0.04, 0.05],
    "num_leaves": [31, 47, 63, 95, 127],
    "min_data_in_leaf": [20, 40, 60, 80, 120, 160],
    "feature_fraction": [0.55, 0.65, 0.75, 0.85, 0.95],
    "bagging_fraction": [0.65, 0.75, 0.85, 0.95],
    "lambda_l2": [0.0, 0.5, 2.0, 5.0, 10.0],
}
seen = set()
while len(trials) < 36:
    cfg = {k: rng.choice(v) for k, v in space.items()}
    key = tuple(sorted(cfg.items()))
    if key in seen: continue
    seen.add(key)
    trials.append(cfg)

results = []
for i, cfg in enumerate(trials):
    params = {**base, **cfg}
    m = lgb.LGBMClassifier(**params)
    m.fit(train[feats], ytr, eval_set=[(val[feats], yv)], categorical_feature=cat)
    p = m.predict_proba(val[feats])[:, 1]
    pr = average_precision_score(yv, p); roc = roc_auc_score(yv, p)
    results.append({**cfg, "val_pr": float(pr), "val_roc": float(roc), "best_iter": int(m.best_iteration_)})
    print(i, round(pr, 4), round(roc, 4), cfg, "iter", m.best_iteration_, flush=True)

results = sorted(results, key=lambda r: -r["val_pr"])
print("\nTOP 8")
for r in results[:8]:
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, ensure_ascii=False))
json.dump(results, open(BASE / "artifacts_v3_tuning.json", "w"), ensure_ascii=False, indent=1)
