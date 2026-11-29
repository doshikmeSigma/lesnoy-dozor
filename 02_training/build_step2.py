import pandas as pd, numpy as np, re, os, json
from pathlib import Path
from scipy.spatial import cKDTree
from math import radians, sin, cos, asin, sqrt

BASE=str(Path(__file__).resolve().parent)
df=pd.read_pickle(BASE+"/data/raw_grid.pkl")
fires=pd.read_csv(BASE+"/data/fire_points_irkutsk_2016_2025.csv", parse_dates=["det_date"])
fires=fires.dropna(subset=["lat","lon"]).copy()
fires["date"]=fires.det_date.dt.normalize()
print("rows",len(df),"fires",len(fires))

CRS="+proj=aea +lat_1=50 +lat_2=60 +lat_0=56 +lon_0=106 +datum=WGS84 +units=m +no_defs"
from pyproj import Transformer
to_xy=Transformer.from_crs("EPSG:4326",CRS,always_xy=True)

fx,fy=to_xy.transform(fires.lon.values,fires.lat.values)
fire_xy=np.c_[fx,fy]
fire_tree=cKDTree(fire_xy)
fire_dates=fires.date.values.astype("datetime64[D]")
fire_area=fires.area_total.values
fire_les=fires.lesnichestvo.values

# static nearest fire attributes for all rows
qx=df.cell_x.values*1000+500; qy=df.cell_y.values*1000+500
qxy=np.c_[qx,qy]
dist_nn, idx_nn=fire_tree.query(qxy,k=1)
df["nearest_fire_dist_km"]=dist_nn/1000
for col in ["lesnichestvo","aviation_zone","forest_purpose","species","forest_type","land_category"]:
    vals=fires[col].values
    df[col+"_near"]=vals[idx_nn]
# positives use their own attributes where available
for col in ["lesnichestvo","aviation_zone","forest_purpose","species","forest_type","land_category"]:
    m=df.label.eq(1)&df[col].notna()
    df.loc[m,col+"_near"]=df.loc[m,col]
    df[col+"_near"]=df[col+"_near"].fillna("unknown")

# historical fire features
def hist_features(row):
    D=np.datetime64(row.date,"D")
    idx=fire_tree.query_ball_point([row.cell_x*1000+500,row.cell_y*1000+500],10000)
    if not idx: return pd.Series({"n_fire_7d":0,"n_fire_14d":0,"n_fire_30d":0,"n_fire_365d":0,"days_since_fire_10km":9999.0})
    ds=fire_dates[idx]
    prior=ds[ds<D]
    if len(prior)==0: return pd.Series({"n_fire_7d":0,"n_fire_14d":0,"n_fire_30d":0,"n_fire_365d":0,"days_since_fire_10km":9999.0})
    d7=(prior>=D-np.timedelta64(7,"D")).sum()
    d14=(prior>=D-np.timedelta64(14,"D")).sum()
    d30=(prior>=D-np.timedelta64(30,"D")).sum()
    d365=(prior>=D-np.timedelta64(365,"D")).sum()
    days=(D-prior.max()).astype(int)
    return pd.Series({"n_fire_7d":int(d7),"n_fire_14d":int(d14),"n_fire_30d":int(d30),"n_fire_365d":int(d365),"days_since_fire_10km":float(days)})
hist=df.apply(hist_features,axis=1)
df=pd.concat([df,hist],axis=1)
print("hist done")

# cell prior counts
cell_dates={}
for (cx,cy),g in fires.groupby(["lat","lon"]):  # placeholder not used
    pass
# use cell coords from raw grid for fires
fxcell=np.floor(fx/1000).astype(int); fycell=np.floor(fy/1000).astype(int)
cell_fire={}
for cx,cy,d in zip(fxcell,fycell,fire_dates):
    cell_fire.setdefault((cx,cy),[]).append(d)
for k in cell_fire: cell_fire[k]=np.sort(np.array(cell_fire[k]))
def cell_prev(row):
    arr=cell_fire.get((row.cell_x,row.cell_y))
    if arr is None: return 0
    return int(np.searchsorted(arr,np.datetime64(row.date,"D"),side="left"))
df["cell_fire_count_prev"]=df.apply(cell_prev,axis=1)

# lesnichestvo historical rates
fires["year"]=fires.det_date.dt.year
les_year=fires.groupby(["lesnichestvo","year"]).agg(n=("area_total","size"),large=("area_total",lambda s:(s>100).mean())).reset_index()
les_hist={}
for les,g in les_year.groupby("lesnichestvo"):
    g=g.sort_values("year")
    cum_n=[]; cum_large=[]; nsum=0; lsum=0
    for _,r in g.iterrows():
        cum_n.append(nsum); cum_large.append(lsum/max(nsum,1)); nsum+=r.n; lsum+=r.large*r.n
    les_hist[les]={int(y):(cn,cl) for y,cn,cl in zip(g.year,cum_n,cum_large)}
def les_feat(row):
    d=les_hist.get(row.lesnichestvo_near,{})
    # use prior years only
    vals=[v for y,v in d.items() if y<row.year]
    if not vals: return pd.Series({"les_fire_count_prev":0,"les_large_rate_prev":0.0})
    return pd.Series({"les_fire_count_prev":vals[-1][0],"les_large_rate_prev":vals[-1][1]})
df=pd.concat([df,df.apply(les_feat,axis=1)],axis=1)
print("les done")

# ISDM features
isdm=pd.read_csv(BASE+"/data/isdm_irkutsk_2016_2025.csv", parse_dates=["first_date"])
isdm=isdm[isdm.first_date.dt.year.between(2021,2025)].copy()
isdm["date"]=isdm.first_date.dt.normalize()
isdm_xy=to_xy.transform(isdm.lon.values,isdm.lat.values)
isdm_xy=np.c_[isdm_xy[0],isdm_xy[1]]
isdm_tree=cKDTree(isdm_xy)
isdm_dates=isdm.date.values.astype("datetime64[D]")
isdm_cand=isdm.is_fire_candidate.values
isdm_tech=isdm.is_technogenic.values
isdm_nf=isdm.is_not_found.values

def isdm_feat(row):
    D=np.datetime64(row.date,"D")
    idx=isdm_tree.query_ball_point([row.cell_x*1000+500,row.cell_y*1000+500],10000)
    if not idx:
        return pd.Series({"isdm_all_1d":0,"isdm_all_3d":0,"isdm_all_7d":0,"isdm_cand_7d":0,"isdm_tech_7d":0,"isdm_nf_7d":0,"isdm_dist_7d":99.0})
    ds=isdm_dates[idx]
    prior=(ds<D)&(ds>=D-np.timedelta64(7,"D"))
    if not prior.any():
        return pd.Series({"isdm_all_1d":0,"isdm_all_3d":0,"isdm_all_7d":0,"isdm_cand_7d":0,"isdm_tech_7d":0,"isdm_nf_7d":0,"isdm_dist_7d":99.0})
    ids=np.array(idx)[prior]
    dd=ds[prior]
    c1=(dd>=D-np.timedelta64(1,"D")).sum()
    c3=(dd>=D-np.timedelta64(3,"D")).sum()
    c7=len(dd)
    cand=isdm_cand[ids].sum(); tech=isdm_tech[ids].sum(); nf=isdm_nf[ids].sum()
    pts=isdm_xy[ids]
    dist=np.sqrt(((pts[:,0]-(row.cell_x*1000+500))**2+(pts[:,1]-(row.cell_y*1000+500))**2)).min()/1000
    return pd.Series({"isdm_all_1d":int(c1),"isdm_all_3d":int(c3),"isdm_all_7d":int(c7),"isdm_cand_7d":int(cand),"isdm_tech_7d":int(tech),"isdm_nf_7d":int(nf),"isdm_dist_7d":float(dist)})
isdmf=df.apply(isdm_feat,axis=1)
df=pd.concat([df,isdmf],axis=1)
print("isdm done")

# weather
w=pd.read_csv(BASE+"/data/weather_irkutsk_daily.csv", parse_dates=["time"])
w["wind_ms"]=w.wind_speed_10m_mean/3.6
w["vpd_kpa"]=0.6108*np.exp(17.27*w.temperature_2m_mean/(w.temperature_2m_mean+237.3))*(1-w.relative_humidity_2m_mean/100)
w=w.sort_values(["point_lat","point_lon","time"]).reset_index(drop=True)
for (plat,plon),idx in w.groupby(["point_lat","point_lon"]).groups.items():
    sub=w.loc[idx].sort_values("time")
    w.loc[sub.index,"precip_3d"]=sub.precipitation_sum.rolling(3,min_periods=1).sum().values
    w.loc[sub.index,"precip_7d"]=sub.precipitation_sum.rolling(7,min_periods=1).sum().values
    w.loc[sub.index,"dry_days_7d"]=(sub.precipitation_sum<1).rolling(7,min_periods=1).sum().values
    w.loc[sub.index,"tmax_3d"]=sub.temperature_2m_mean.rolling(3,min_periods=1).max().values
    w.loc[sub.index,"rhmin_3d"]=sub.relative_humidity_2m_mean.rolling(3,min_periods=1).min().values
    w.loc[sub.index,"windmax_3d"]=sub.wind_ms.rolling(3,min_periods=1).max().values
# days since rain per point
w["days_since_rain"]=0
for (plat,plon),idx in w.groupby(["point_lat","point_lon"]).groups.items():
    sub=w.loc[idx].sort_values("time")
    cnt=0
    vals=[]
    for p in sub.precipitation_sum.values:
        cnt=0 if p>=1 else cnt+1
        vals.append(cnt)
    w.loc[sub.index,"days_since_rain"]=vals

# nearest weather point per row
df=df.rename(columns={"wind_ms":"fire_wind_ms"})
wpts=w[["point_lat","point_lon"]].drop_duplicates().values
wxy=to_xy.transform(wpts[:,1],wpts[:,0]); wxy=np.c_[wxy[0],wxy[1]]
wtree=cKDTree(wxy)
dist_w, idx_w=wtree.query(qxy,k=1)
df["weather_dist_km"]=dist_w/1000
df["weather_lat"]=wpts[idx_w,0]; df["weather_lon"]=wpts[idx_w,1]
# map date+point to weather row
wkey=w.set_index(["point_lat","point_lon","time"])
# merge via MultiIndex
df["_plat"]=df.weather_lat; df["_plon"]=df.weather_lon; df["_time"]=df.date
wsel=w.rename(columns={"point_lat":"_plat","point_lon":"_plon","time":"_time"})
cols=["_plat","_plon","_time","temperature_2m_mean","relative_humidity_2m_mean","wind_ms","precipitation_sum","soil_moisture_0_to_7cm_mean","vpd_kpa","precip_3d","precip_7d","dry_days_7d","tmax_3d","rhmin_3d","windmax_3d","days_since_rain","elevation"]
df=df.merge(wsel[cols],on=["_plat","_plon","_time"],how="left")
df=df.drop(columns=["_plat","_plon","_time"])
print("weather done, missing",df.temperature_2m_mean.isna().mean())

# normalize categorical whitespace
for col in ["lesnichestvo_near","aviation_zone_near","forest_purpose_near","species_near","forest_type_near","land_category_near"]:
    df[col]=df[col].astype(str).str.replace(r"\s+"," ",regex=True).str.strip()
# remove leak / add triage target
df=df.drop(columns=["nearest_fire_dist_km"],errors="ignore")
df["is_large"]=(df.area_sum>100).astype(int)
df.to_csv(BASE+"/data/starter_irkutsk_2021_2025.csv",index=False)
print("saved",df.shape)
print(df[["label","n_fire_7d","isdm_all_7d","temperature_2m_mean","wind_ms"]].describe().round(2).to_string())
