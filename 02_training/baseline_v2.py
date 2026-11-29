import pandas as pd, numpy as np, json, warnings
from pathlib import Path
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_recall_curve
warnings.filterwarnings("ignore")

BASE=str(Path(__file__).resolve().parent)
df=pd.read_csv(BASE+"/data/starter_v2.csv",low_memory=False)
df["date"]=pd.to_datetime(df.date)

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
feats=num+cat
for c in cat:
    df[c]=df[c].astype("category")

train=df[df.year<=2023]; val=df[df.year==2024]; test=df[df.year==2025]
print("splits",len(train),len(val),len(test),"pos rates",train.label.mean().round(3),val.label.mean().round(3),test.label.mean().round(3))

def metrics(y,p,area=None,name="m"):
    roc=roc_auc_score(y,p); pr=average_precision_score(y,p); brier=brier_score_loss(y,p)
    order=np.argsort(-p); yy=np.array(y)[order]
    out={"name":name,"n":int(len(y)),"pos":int(np.sum(y)),"roc_auc":float(roc),"pr_auc":float(pr),
         "brier":float(brier),"pr_auc_random":float(np.mean(y))}
    for q in [0.01,0.05,0.1,0.2,0.3,0.5]:
        k=max(1,int(len(y)*q)); out[f"capture_pos_top{int(q*100)}"]=float(yy[:k].sum()/yy.sum())
        if area is not None:
            aa=np.array(area)[order]; out[f"capture_area_top{int(q*100)}"]=float(aa[:k].sum()/aa.sum())
    prec,rec,thr=precision_recall_curve(y,p); f1=2*prec*rec/(prec+rec+1e-9); bi=np.nanargmax(f1)
    out["best_f1"]=float(f1[bi]); out["precision_at_best"]=float(prec[bi]); out["recall_at_best"]=float(rec[bi])
    print(name, json.dumps({k:round(v,4) if isinstance(v,float) else v for k,v in out.items()},ensure_ascii=False))
    return out

res={}
res["random_val"]=metrics(val.label.values, np.full(len(val),train.label.mean()), val.area_sum.values, "random_val")
res["random_test"]=metrics(test.label.values, np.full(len(test),train.label.mean()), test.area_sum.values, "random_test")

params=dict(objective="binary",learning_rate=0.04,num_leaves=63,min_data_in_leaf=80,
            feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,verbose=-1,seed=42,
            n_estimators=1200,early_stopping_rounds=80,metric="average_precision")
model=lgb.LGBMClassifier(**params)
model.fit(train[feats],train.label,eval_set=[(val[feats],val.label)],eval_metric="average_precision",categorical_feature=cat)
p_val=model.predict_proba(val[feats])[:,1]; p_test=model.predict_proba(test[feats])[:,1]
res["lgbm_val"]=metrics(val.label.values,p_val,val.area_sum.values,"lgbm_val")
res["lgbm_test"]=metrics(test.label.values,p_test,test.area_sum.values,"lgbm_test")
pred=test[["cell_x","cell_y","date","label","area_sum","is_large"]].copy()
pred["prob"]=p_test
pred.to_csv(BASE+"/artifacts_v2/test_predictions_2025.csv",index=False)

# feature importance
imp=pd.DataFrame({"feature":feats,"gain":model.booster_.feature_importance("gain")}).sort_values("gain",ascending=False)
print("\nTOP FEATURES\n",imp.head(20).to_string(index=False))
imp.to_csv(BASE+"/artifacts_v2/importance.csv",index=False)

# gains on test
order=np.argsort(-p_test); yy=np.array(test.label.values)[order]; aa=np.array(test.area_sum.values)[order]
gains=pd.DataFrame({"frac_rows":np.arange(1,len(order)+1)/len(order),
                    "cum_pos":np.cumsum(yy)/yy.sum(),
                    "cum_area":np.cumsum(aa)/aa.sum()})
gains.to_csv(BASE+"/artifacts_v2/gains.csv",index=False)
json.dump(res,open(BASE+"/artifacts_v2/metrics.json","w"),indent=1,ensure_ascii=False)
model.booster_.save_model(BASE+"/artifacts_v2/model_v2.txt")
json.dump({"features":feats,"categorical":cat,"numeric":num},open(BASE+"/artifacts_v2/feature_columns_v2.json","w"),indent=1,ensure_ascii=False)
print("\nsaved metrics")
