import pandas as pd, numpy as np, json
from pathlib import Path
from pyproj import Transformer
from scipy.spatial import cKDTree

BASE=str(Path(__file__).resolve().parent)
df=pd.read_csv(BASE+"/data/starter_irkutsk_2021_2025.csv",low_memory=False)
df["date"]=pd.to_datetime(df.date)
fires=pd.read_csv(BASE+"/data/fire_points_irkutsk_2016_2025.csv",parse_dates=["det_date"]).dropna(subset=["lat","lon"]).copy()
fires["date"]=fires.det_date.dt.normalize()
CRS="+proj=aea +lat_1=50 +lat_2=60 +lat_0=56 +lon_0=106 +datum=WGS84 +units=m +no_defs"
to_xy=Transformer.from_crs("EPSG:4326",CRS,always_xy=True)

# ---------- weather aggregates + Nesterov ----------
w=pd.read_csv(BASE+"/data/weather_irkutsk_daily.csv",parse_dates=["time"])
w["wind_ms"]=w.wind_speed_10m_mean/3.6
w["vpd_kpa"]=0.6108*np.exp(17.27*w.temperature_2m_mean/(w.temperature_2m_mean+237.3))*(1-w.relative_humidity_2m_mean/100)
# dew point (Magnus)
rh=w.relative_humidity_2m_mean.clip(1,100)
gamma=np.log(rh/100)+17.27*w.temperature_2m_mean/(237.3+w.temperature_2m_mean)
w["td"]=237.3*gamma/(17.27-gamma)
w["dryness"]=np.maximum(w.temperature_2m_mean,0)*np.maximum(w.temperature_2m_mean-w.td,0)
w=w.sort_values(["point_lat","point_lon","time"]).reset_index(drop=True)
w["nesterov"]=0.0
w["precip_14d"]=0.0; w["precip_30d"]=0.0; w["tmax_7d"]=0.0; w["vpd_max_7d"]=0.0
w["rhmin_7d"]=0.0; w["windmax_7d"]=0.0; w["soil_anom_7d"]=0.0
w["dry_days_14d"]=0.0
w["wind_dir_sin"]=np.sin(np.deg2rad(w.wind_direction_10m_dominant.fillna(0)))
w["wind_dir_cos"]=np.cos(np.deg2rad(w.wind_direction_10m_dominant.fillna(0)))
for (plat,plon),idx in w.groupby(["point_lat","point_lon"]).groups.items():
    sub=w.loc[idx].sort_values("time").copy()
    nes=[]; cur=0.0
    for p,d in zip(sub.precipitation_sum.values, sub.dryness.values):
        cur=0.0 if p>=3 else cur+d
        nes.append(cur)
    w.loc[sub.index,"nesterov"]=nes
    specs=[("precip_14d",sub.precipitation_sum,14,"sum"),("precip_30d",sub.precipitation_sum,30,"sum"),
           ("tmax_7d",sub.temperature_2m_mean,7,"max"),("vpd_max_7d",sub.vpd_kpa,7,"max"),
           ("rhmin_7d",sub.relative_humidity_2m_mean,7,"min"),("windmax_7d",sub.wind_ms,7,"max"),
           ("dry_days_14d",sub.precipitation_sum,14,"dry")]
    for col,series,win,fn in specs:
        if fn=="dry":
            w.loc[sub.index,col]=(series<1).rolling(win,min_periods=1).sum().values
        elif fn=="sum":
            w.loc[sub.index,col]=series.rolling(win,min_periods=1).sum().values
        elif fn=="max":
            w.loc[sub.index,col]=series.rolling(win,min_periods=1).max().values
        elif fn=="min":
            w.loc[sub.index,col]=series.rolling(win,min_periods=1).min().values
    w.loc[sub.index,"soil_anom_7d"]=sub.soil_moisture_0_to_7cm_mean - sub.soil_moisture_0_to_7cm_mean.rolling(7,min_periods=1).mean().values
# KPO classes by Nesterov (rough official-ish thresholds)
w["kpo_class"]=pd.cut(w.nesterov,[-1,300,1000,4000,10000,1e9],labels=[1,2,3,4,5]).astype(float)
cols=["point_lat","point_lon","time","nesterov","kpo_class","precip_14d","precip_30d","tmax_7d","vpd_max_7d","rhmin_7d","windmax_7d","soil_anom_7d","dry_days_14d","wind_dir_sin","wind_dir_cos"]
df=df.merge(w[cols].rename(columns={"point_lat":"weather_lat","point_lon":"weather_lon","time":"date"}),
            on=["weather_lat","weather_lon","date"],how="left")
print("weather v2 done",df.nesterov.isna().mean())

# ---------- fire history multi-radius ----------
fx,fy=to_xy.transform(fires.lon.values,fires.lat.values); fxy=np.c_[fx,fy]; ftree=cKDTree(fxy)
fd=fires.date.values.astype("datetime64[D]"); farea=fires.area_total.values
qx=df.cell_x.values*1000+500; qy=df.cell_y.values*1000+500
res=[]
for i,(x,y,D) in enumerate(zip(qx,qy,df.date.values.astype("datetime64[D]"))):
    idx=ftree.query_ball_point([x,y],20000)
    if not idx:
        res.append((0,0,0,0,0,0,0,0,99.0,0)); continue
    ds=fd[idx]; ar=farea[idx]; prior=ds<D
    if not prior.any():
        res.append((0,0,0,0,0,0,0,0,99.0,0)); continue
    ds=ds[prior]; ar=ar[prior]; pts=fxy[idx][prior]
    d=np.sqrt(((pts[:,0]-x)**2+(pts[:,1]-y)**2))/1000
    def cnt(km,days):
        m=(d<=km)&(ds>=D-np.timedelta64(days,"D"))
        return int(m.sum())
    res.append((cnt(5,1),cnt(5,3),cnt(10,3),cnt(20,3),cnt(5,7),cnt(10,7),cnt(20,7),cnt(10,365),
                float(d.min()) if len(d) else 99.0, int(((ar>100)&(d<=10)&(ds>=D-np.timedelta64(365,"D"))).sum())))
df[["fire_5km_1d","fire_5km_3d","fire_10km_3d","fire_20km_3d","fire_5km_7d","fire_10km_7d","fire_20km_7d","fire_10km_365d","prev_fire_dist_km","prev_large_10km_365d"]]=pd.DataFrame(res,index=df.index)
print("fire v2 done")

# ---------- ISDM multi-radius / windows ----------
isdm=pd.read_csv(BASE+"/data/isdm_irkutsk_2016_2025.csv",parse_dates=["first_date"])
isdm=isdm[isdm.first_date.dt.year.between(2021,2025)].copy(); isdm["date"]=isdm.first_date.dt.normalize()
ix,iy=to_xy.transform(isdm.lon.values,isdm.lat.values); ixy=np.c_[ix,iy]; itree=cKDTree(ixy)
idates=isdm.date.values.astype("datetime64[D]"); icand=isdm.is_fire_candidate.values; itech=isdm.is_technogenic.values; inf=isdm.is_not_found.values
res=[]
for x,y,D in zip(qx,qy,df.date.values.astype("datetime64[D]")):
    idx=itree.query_ball_point([x,y],20000)
    if not idx:
        res.append((0,0,0,0,0,0,0,0,0,0,99.0)); continue
    ds=idates[idx]; prior=ds<D
    if not prior.any():
        res.append((0,0,0,0,0,0,0,0,0,0,99.0)); continue
    ids=np.array(idx)[prior]; ds=ds[prior]; pts=ixy[ids]
    d=np.sqrt(((pts[:,0]-x)**2+(pts[:,1]-y)**2))/1000
    def cnt(km,days):
        m=(d<=km)&(ds>=D-np.timedelta64(days,"D"))
        return int(m.sum())
    cand=cnt(10,7); tech=int(((d<=10)&(ds>=D-np.timedelta64(7,"D"))&itech[ids]).sum()); nf=int(((d<=10)&(ds>=D-np.timedelta64(7,"D"))&inf[ids]).sum())
    res.append((cnt(5,1),cnt(5,3),cnt(10,1),cnt(10,3),cnt(20,3),cnt(20,7),cand,tech,nf,cnt(10,14),float(d.min()) if len(d) else 99.0))
# 11 columns expected; fix
res=[r if len(r)==11 else (r+(0,)) for r in res]
df[["isdm_5km_1d","isdm_5km_3d","isdm_10km_1d","isdm_10km_3d","isdm_20km_3d","isdm_20km_7d","isdm_cand_10km_7d","isdm_tech_10km_7d","isdm_nf_10km_7d","isdm_10km_14d","isdm_prev_dist_km"]]=pd.DataFrame(res,index=df.index)
print("isdm v2 done")

# static settlement distance proxy: nearest fire's distance_km
fx2,fy2=to_xy.transform(fires.lon.values,fires.lat.values); ftree2=cKDTree(np.c_[fx2,fy2])
dist,idx=ftree2.query(np.c_[qx,qy],k=1)
df["settlement_distance_near"]=fires.distance_km.values[idx]
df["nearest_fire_dist_static"]=dist/1000

df.to_csv(BASE+"/data/starter_v2.csv",index=False)
print("saved v2",df.shape)
