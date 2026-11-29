import pandas as pd, numpy as np, json, warnings, time
from pathlib import Path
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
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
for c in cat:
    df[c] = df[c].astype("category")
train = df[df.year <= 2023]; val = df[df.year == 2024]; test = df[df.year == 2025]


def evaluate(name, y, p, area):
    order = np.argsort(-p); yy = np.array(y)[order]; aa = np.array(area)[order]
    out = {"name": name, "n": len(y), "pos": int(np.sum(y)),
           "roc": round(roc_auc_score(y, p), 4), "pr": round(average_precision_score(y, p), 4),
           "brier": round(brier_score_loss(y, p), 4), "base": round(float(np.mean(y)), 4)}
    for q in (10, 20, 30, 50):
        k = max(1, int(len(y) * q / 100))
        out[f"pos_top{q}"] = round(float(yy[:k].sum() / yy.sum()), 4)
        out[f"area_top{q}"] = round(float(aa[:k].sum() / aa.sum()), 4)
    print(json.dumps(out, ensure_ascii=False))
    return out


params = dict(objective="binary", learning_rate=0.04, num_leaves=63, min_data_in_leaf=80,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=42,
              n_estimators=1200, early_stopping_rounds=80, metric="average_precision")

results = {}
for tag, feats in [("v2", v2_num + cat), ("v3", v2_num + new_num + cat)]:
    t0 = time.time()
    m = lgb.LGBMClassifier(**params)
    m.fit(train[feats], train.label, eval_set=[(val[feats], val.label)],
          eval_metric="average_precision", categorical_feature=cat)
    p_val = m.predict_proba(val[feats])[:, 1]; p_test = m.predict_proba(test[feats])[:, 1]
    results[tag + "_val"] = evaluate(tag + "_val", val.label.values, p_val, val.area_sum.values)
    results[tag + "_test"] = evaluate(tag + "_test", test.label.values, p_test, test.area_sum.values)
    print(tag, "best_iter", m.best_iteration_, "time", round(time.time() - t0, 1))
    imp = pd.DataFrame({"feature": feats, "gain": m.booster_.feature_importance("gain")}).sort_values("gain", ascending=False)
    print(imp.head(20).to_string(index=False))
    results[tag + "_importance"] = imp.head(30).to_dict("records")
    results[tag + "_best_iter"] = int(m.best_iteration_)

json.dump(results, open(BASE / "artifacts_v3_experiment.json", "w"), ensure_ascii=False, indent=1)
