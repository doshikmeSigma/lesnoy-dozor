import pandas as pd, numpy as np, re, os, json
from pathlib import Path
from pyproj import Transformer
from scipy.spatial import cKDTree
from math import radians, sin, cos, asin, sqrt

BASE=str(Path(__file__).resolve().parent)
os.makedirs(BASE+"/data", exist_ok=True)

# ---------- load fire points ----------
f=pd.read_csv(BASE+"/data/fire_points_irkutsk_2016_2025.csv", parse_dates=["det_date"])
f=f[(f.det_date.dt.year>=2021)&(f.det_date.dt.year<=2025)].copy()
f=f.dropna(subset=["lat","lon"]).copy()
print("fires",len(f), "years", f.det_date.dt.year.value_counts().sort_index().to_dict())

# ---------- projection ----------
CRS="+proj=aea +lat_1=50 +lat_2=60 +lat_0=56 +lon_0=106 +datum=WGS84 +units=m +no_defs"
to_xy=Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
to_ll=Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
x,y=to_xy.transform(f.lon.values, f.lat.values)
f["x"]=x; f["y"]=y
f["cell_x"]=np.floor(f.x/1000).astype(int)
f["cell_y"]=np.floor(f.y/1000).astype(int)
print("bbox x",f.x.min(),f.x.max(),"y",f.y.min(),f.y.max())

# representative fire per cell-day: largest area
f["date"]=f.det_date.dt.normalize()
f=f.sort_values(["area_total"],ascending=False)
agg=f.groupby(["cell_x","cell_y","date"]).agg(
    n_fires=("area_total","size"),
    area_sum=("area_total","sum"),
    area_max=("area_total","max"),
    lat=("lat","first"), lon=("lon","first"),
    lesnichestvo=("lesnichestvo","first"),
    aviation_zone=("aviation_zone","first"),
    forest_purpose=("forest_purpose","first"),
    species=("species","first"),
    forest_type=("forest_type","first"),
    land_category=("land_category","first"),
    det_method=("det_method","first"),
    wind_ms=("wind_ms","first"),
    distance_km=("distance_km","first"),
).reset_index()
agg["label"]=1
print("positive cell-days",len(agg))
print(agg.groupby(agg.date.dt.year).size().to_string())

# cell centers lat/lon
cx=(agg.cell_x.values*1000+500); cy=(agg.cell_y.values*1000+500)
lon,lat=to_ll.transform(cx,cy)
agg["cell_lat"]=lat; agg["cell_lon"]=lon

# all fire points for historical features
allx,ally=to_xy.transform(f.lon.values, f.lat.values)
fire_xy=np.c_[allx,ally]
fire_dates=f.date.values.astype("datetime64[D]")
fire_tree=cKDTree(fire_xy)

# positive cell centers for exclusion
pos_xy=np.c_[agg.cell_x.values*1000+500, agg.cell_y.values*1000+500]
pos_dates=agg.date.values.astype("datetime64[D]")
pos_by_date={}
for i,d in enumerate(pos_dates):
    pos_by_date.setdefault(d,[]).append(i)
# KDTree per date would be many; use brute force on date window
# precompute positives sorted by date
order=np.argsort(pos_dates)
sorted_dates=pos_dates[order]
sorted_xy=pos_xy[order]

def near_positive(x0,y0,d0,radius=5000,days=3):
    lo=np.searchsorted(sorted_dates, d0-np.timedelta64(days,"D"), side="left")
    hi=np.searchsorted(sorted_dates, d0+np.timedelta64(days,"D"), side="right")
    if hi<=lo: return False
    pts=sorted_xy[lo:hi]
    d2=((pts[:,0]-x0)**2+(pts[:,1]-y0)**2)
    return bool((d2 < radius*radius).any())

# ---------- negative sampling ----------
rng=np.random.default_rng(42)
neg_rows=[]
seen=set()
for i,r in agg.iterrows():
    d0=np.datetime64(r.date,"D")
    for k in range(5):
        for attempt in range(30):
            # spatial offset within 30 km disk
            ang=rng.uniform(0,2*np.pi); rad=30_000*np.sqrt(rng.uniform(0,1))
            x0=r.cell_x*1000+500+rad*np.cos(ang)
            y0=r.cell_y*1000+500+rad*np.sin(ang)
            cx0=int(np.floor(x0/1000)); cy0=int(np.floor(y0/1000))
            # date: 2 same-day, 3 random day in same month
            if k<2:
                dd=r.date
            else:
                # random day in same month/year
                month_start=pd.Timestamp(year=r.date.year,month=r.date.month,day=1)
                days_in=pd.Period(month_start,freq="M").days_in_month
                dd=month_start+pd.Timedelta(days=int(rng.integers(0,days_in)))
            key=(cx0,cy0,np.datetime64(dd,"D"))
            if key in seen: continue
            if near_positive(cx0*1000+500,cy0*1000+500,np.datetime64(dd,"D"),5000,3):
                continue
            # keep within broad bbox of fires +/- 30 km
            if not (f.x.min()-30000 <= cx0*1000+500 <= f.x.max()+30000 and f.y.min()-30000 <= cy0*1000+500 <= f.y.max()+30000):
                continue
            seen.add(key)
            lon0,lat0=to_ll.transform(cx0*1000+500,cy0*1000+500)
            neg_rows.append({"cell_x":cx0,"cell_y":cy0,"date":pd.Timestamp(dd),"n_fires":0,"area_sum":0.0,"area_max":0.0,
                             "lat":lat0,"lon":lon0,"cell_lat":lat0,"cell_lon":lon0,"label":0,
                             "lesnichestvo":None,"aviation_zone":None,"forest_purpose":None,"species":None,
                             "forest_type":None,"land_category":None,"det_method":None,"wind_ms":np.nan,"distance_km":np.nan})
            break
neg=pd.DataFrame(neg_rows)
print("negatives",len(neg),"positives",len(agg))
df=pd.concat([agg,neg],ignore_index=True)
df["date"]=pd.to_datetime(df["date"])
df["year"]=df.date.dt.year; df["month"]=df.date.dt.month; df["doy"]=df.date.dt.dayofyear
df["week"]=df.date.dt.isocalendar().week.astype(int)
df["is_weekend"]=df.date.dt.weekday.isin([5,6]).astype(int)
print(df.label.value_counts().to_string())
df.to_pickle(BASE+"/data/raw_grid.pkl")
print("saved raw_grid",df.shape)
