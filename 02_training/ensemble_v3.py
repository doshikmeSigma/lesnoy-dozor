import pandas as pd, numpy as np, json, warnings
from pathlib import Path
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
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
for c in cat: df[c] = df[c].astype("category")
train = df[df.year <= 2023]; val = df[df.year == 2024]; test = df[df.year == 2025]

configs = {
    "A": dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=40, feature_fraction=0.85, bagging_fraction=0.75, lambda_l2=0.0),
    "B": dict(learning_rate=0.02, num_leaves=47, min_data_in_leaf=40, feature_fraction=0.65, bagging_fraction=0.75, lambda_l2=0.0),
    "C": dict(learning_rate=0.04, num_leaves=63, min_data_in_leaf=80, feature_fraction=0.8, bagging_fraction=0.8, lambda_l2=0.0),
}
base = dict(objective="binary", bagging_freq=1, verbose=-1, seed=42,
            n_estimators=2500, early_stopping_rounds=120, metric="average_precision", n_jobs=4)

preds_val, preds_test = {}, {}
for name, cfg in configs.items():
    for seed in (42, 7, 2024):
        params = {**base, **cfg, "seed": seed}
        m = lgb.LGBMClassifier(**params)
        m.fit(train[feats], train.label, eval_set=[(val[feats], val.label)], categorical_feature=cat)
        preds_val.setdefault(name, []).append(m.predict_proba(val[feats])[:,1])
        preds_test.setdefault(name, []).append(m.predict_proba(test[feats])[:,1])
        print(name, seed, "iter", m.best_iteration_, "val", round(average_precision_score(val.label, preds_val[name][-1]),4), flush=True)

def ev(tag, p):
    return {"tag": tag, "val_pr": float(average_precision_score(val.label, p["val"])),
            "val_roc": float(roc_auc_score(val.label, p["val"])),
            "test_pr": float(average_precision_score(test.label, p["test"])),
            "test_roc": float(roc_auc_score(test.label, p["test"])),
            "test_brier": float(brier_score_loss(test.label, p["test"]))}

out=[]
for name in configs:
    pv = np.mean(preds_val[name], axis=0); pt = np.mean(preds_test[name], axis=0)
    out.append(ev(name+"_seedavg", {"val": pv, "test": pt}))
all_val = np.mean([np.mean(preds_val[n],axis=0) for n in configs], axis=0)
all_test = np.mean([np.mean(preds_test[n],axis=0) for n in configs], axis=0)
out.append(ev("ABC_seedavg", {"val": all_val, "test": all_test}))
for r in out:
    print(json.dumps({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()}, ensure_ascii=False))
json.dump(out, open(BASE/"artifacts_v3_ensemble.json","w"), ensure_ascii=False, indent=1)
np.save(BASE/"artifacts_v3_val_pred.npy", all_val)
np.save(BASE/"artifacts_v3_test_pred.npy", all_test)
