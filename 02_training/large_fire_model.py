import pandas as pd, numpy as np, json, warnings
from pathlib import Path
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
warnings.filterwarnings("ignore")
BASE=str(Path(__file__).resolve().parent)
d=pd.read_csv(BASE+"/data/starter_v2.csv",low_memory=False); d["date"]=pd.to_datetime(d.date)
num=["cell_lat","cell_lon","year","month","doy","week","is_weekend",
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
cat=["lesnichestvo_near","aviation_zone_near","forest_purpose_near","species_near","forest_type_near","land_category_near"]
for c in cat: d[c]=d[c].astype("category")
train=d[d.year<=2023]; val=d[d.year==2024]; test=d[d.year==2025]
params=dict(objective="binary",learning_rate=0.04,num_leaves=63,min_data_in_leaf=80,feature_fraction=0.8,
            bagging_fraction=0.8,bagging_freq=1,verbose=-1,seed=42,n_estimators=1200,early_stopping_rounds=80,metric="average_precision")
m=lgb.LGBMClassifier(**params)
m.fit(train[num+cat],train.is_large,eval_set=[(val[num+cat],val.is_large)],eval_metric="average_precision",categorical_feature=cat)
for name,part in [("val",val),("test",test)]:
    p=m.predict_proba(part[num+cat])[:,1]; y=part.is_large.values
    order=np.argsort(-p); yy=y[order]; aa=part.area_sum.values[order]
    out={"roc":round(roc_auc_score(y,p),3),"pr":round(average_precision_score(y,p),3),"base":round(y.mean(),3),"brier":round(brier_score_loss(y,p),3)}
    for q in [0.1,0.2,0.3,0.5]:
        k=max(1,int(len(y)*q)); out[f"cap_large_top{int(q*100)}"]=round(yy[:k].sum()/y.sum(),3); out[f"cap_area_top{int(q*100)}"]=round(aa[:k].sum()/aa.sum(),3)
    print(name,out)
imp=pd.DataFrame({"feature":num+cat,"gain":m.booster_.feature_importance("gain")}).sort_values("gain",ascending=False)
print(imp.head(15).to_string(index=False))
