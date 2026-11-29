import pandas as pd, numpy as np, json, warnings, sys
from pathlib import Path
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE / "data/starter_v4.csv", low_memory=False, parse_dates=["date"])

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
v4_new = ["fire_10km_1d", "fire_10km_14d", "fire_20km_14d", "fire_5km_14d",
          "fire_10km_30d", "fire_20km_30d", "days_since_fire_5km", "days_since_fire_20km",
          "fire_prev_dist_30d", "isdm_5km_7d", "isdm_20km_1d", "isdm_20km_14d", "isdm_cand_5km_7d",
          "settlement_dist_mean_10km_pre2021", "settlement_dist_min_10km_pre2021",
          "n_fire_pre2021_10km", "dist_large_fire_pre2021",
          "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2", "cell_fire_count_prev_norm",
          "vpd_max_14d", "rhmin_14d", "tmax_14d", "windmax_14d", "precip_7d_ratio"]
for c in cat: df[c] = df[c].astype("category")
train = df[df.year <= 2023]; val = df[df.year == 2024]; test = df[df.year == 2025]
params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=40,
              feature_fraction=0.85, bagging_fraction=0.75, bagging_freq=1, verbose=-1, seed=42,
              n_estimators=2500, early_stopping_rounds=120, metric="average_precision", n_jobs=4)

for tag, feats in [("v3", v2_num+new_num+cat), ("v4", v2_num+new_num+v4_new+cat)]:
    m = lgb.LGBMClassifier(**params)
    m.fit(train[feats], train.label, eval_set=[(val[feats], val.label)], categorical_feature=cat)
    pv = m.predict_proba(val[feats])[:,1]; pt = m.predict_proba(test[feats])[:,1]
    print(tag, "iter", m.best_iteration_,
          "val", round(average_precision_score(val.label,pv),4), round(roc_auc_score(val.label,pv),4),
          "test", round(average_precision_score(test.label,pt),4), round(roc_auc_score(test.label,pt),4),
          "brier", round(brier_score_loss(test.label,pt),4), flush=True)
