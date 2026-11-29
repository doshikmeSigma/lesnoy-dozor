"""Add a second, compact batch of leak-safe features to starter_v3 -> starter_v4."""
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
CRS = "+proj=aea +lat_1=50 +lat_2=60 +lat_0=56 +lon_0=106 +datum=WGS84 +units=m +no_defs"
to_xy = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)

df = pd.read_csv(DATA / "starter_v3.csv", low_memory=False, parse_dates=["date"])
fires = pd.read_csv(DATA / "fire_points_irkutsk_2016_2025.csv", parse_dates=["det_date"]).dropna(subset=["lat", "lon"]).copy()
fires["date"] = fires.det_date.dt.normalize()
fx, fy = to_xy.transform(fires.lon.values, fires.lat.values)
fire_dates = fires.date.values.astype("datetime64[D]")
fire_xy = np.c_[fx, fy]
fire_area = fires.area_total.fillna(0).values
fire_dist = fires.distance_km.fillna(99).values
tree = cKDTree(fire_xy)

# ISDM points
isdm = pd.read_csv(DATA / "isdm_irkutsk_2016_2025.csv", parse_dates=["first_date"])
isdm = isdm[isdm.first_date.dt.year.between(2016, 2025)].copy()
isdm["date"] = isdm.first_date.dt.normalize()
ix, iy = to_xy.transform(isdm.lon.values, isdm.lat.values)
isdm_dates = isdm.date.values.astype("datetime64[D]")
isdm_xy = np.c_[ix, iy]
isdm_tree = cKDTree(isdm_xy)
isdm_cand = isdm.is_fire_candidate.values

qxy = np.c_[df.cell_x.values * 1000 + 500, df.cell_y.values * 1000 + 500]
ball20 = tree.query_ball_point(qxy, 20000)
ball_isdm = isdm_tree.query_ball_point(qxy, 20000)

cols = ["fire_10km_1d", "fire_10km_14d", "fire_20km_14d", "fire_5km_14d",
        "fire_10km_30d", "fire_20km_30d", "days_since_fire_5km", "days_since_fire_20km",
        "fire_prev_dist_30d", "isdm_5km_7d", "isdm_20km_1d", "isdm_20km_14d",
        "isdm_cand_5km_7d"]
vals = {c: [] for c in cols}
for x, y, D, idx, iidx in zip(df.cell_x.values, df.cell_y.values,
                              df.date.values.astype("datetime64[D]"), ball20, ball_isdm):
    fx0 = x * 1000 + 500; fy0 = y * 1000 + 500
    if len(idx):
        pts = fire_xy[np.asarray(idx, dtype=int)]
        ds = fire_dates[np.asarray(idx, dtype=int)]
        dist = np.sqrt(((pts[:, 0] - fx0) ** 2 + (pts[:, 1] - fy0) ** 2)) / 1000
        prior = ds < D
    else:
        dist = np.array([]); ds = np.array([], dtype="datetime64[D]"); prior = np.array([], dtype=bool)

    def cnt(km, days):
        if len(ds) == 0: return 0
        m = (dist <= km) & (ds >= D - days) & (ds < D)
        return int(m.sum())

    def days_since(km):
        if len(ds) == 0: return 9999.0
        m = (dist <= km) & prior
        return float((D - ds[m].max()).astype(int)) if m.any() else 9999.0

    vals["fire_10km_1d"].append(cnt(10, 1))
    vals["fire_10km_14d"].append(cnt(10, 14))
    vals["fire_20km_14d"].append(cnt(20, 14))
    vals["fire_5km_14d"].append(cnt(5, 14))
    vals["fire_10km_30d"].append(cnt(10, 30))
    vals["fire_20km_30d"].append(cnt(20, 30))
    vals["days_since_fire_5km"].append(days_since(5))
    vals["days_since_fire_20km"].append(days_since(20))

    m = (dist <= 20) & prior
    vals["fire_prev_dist_30d"].append(float(dist[m & (ds >= D - 30)].min()) if (m & (ds >= D - 30)).any() else 99.0)

    if len(iidx):
        ids = np.asarray(iidx, dtype=int)
        ipts = isdm_xy[ids]; ids_d = isdm_dates[ids]
        idist = np.sqrt(((ipts[:, 0] - fx0) ** 2 + (ipts[:, 1] - fy0) ** 2)) / 1000
        def icnt(km, days):
            mm = (idist <= km) & (ids_d >= D - days) & (ids_d < D)
            return int(mm.sum())
        vals["isdm_5km_7d"].append(icnt(5, 7))
        vals["isdm_20km_1d"].append(icnt(20, 1))
        vals["isdm_20km_14d"].append(icnt(20, 14))
        mm = (idist <= 5) & (ids_d >= D - 7) & (ids_d < D) & isdm_cand[ids].astype(bool)
        vals["isdm_cand_5km_7d"].append(int(mm.sum()))
    else:
        for c in ["isdm_5km_7d", "isdm_20km_1d", "isdm_20km_14d", "isdm_cand_5km_7d"]:
            vals[c].append(0)

for c, v in vals.items():
    df[c] = v

# static pre-2021 settlement proxy and large-fire distance
pre = fires[fires.date < pd.Timestamp("2021-01-01")]
pre_xy = fire_xy[fires.date.values < np.datetime64("2021-01-01")]
pre_tree = cKDTree(pre_xy) if len(pre_xy) else None
pre_dist = fire_dist[fires.date.values < np.datetime64("2021-01-01")]
pre_area = fire_area[fires.date.values < np.datetime64("2021-01-01")]
mean_set, min_set, n10, near_large = [], [], [], []
for (x, y) in zip(df.cell_x.values, df.cell_y.values):
    q = [x * 1000 + 500, y * 1000 + 500]
    if pre_tree is None:
        mean_set.append(99.0); min_set.append(99.0); n10.append(0); near_large.append(99.0); continue
    idx = pre_tree.query_ball_point(q, 10000)
    if idx:
        mean_set.append(float(np.mean(pre_dist[idx]))); min_set.append(float(np.min(pre_dist[idx]))); n10.append(len(idx))
    else:
        mean_set.append(99.0); min_set.append(99.0); n10.append(0)
    li = pre_tree.query_ball_point(q, 50000)
    li = [i for i in li if pre_area[i] > 100]
    if li:
        pts = pre_xy[li]
        near_large.append(float(np.sqrt(((pts[:, 0] - q[0]) ** 2 + (pts[:, 1] - q[1]) ** 2)).min() / 1000))
    else:
        near_large.append(99.0)
df["settlement_dist_mean_10km_pre2021"] = mean_set
df["settlement_dist_min_10km_pre2021"] = min_set
df["n_fire_pre2021_10km"] = n10
df["dist_large_fire_pre2021"] = near_large

# calendar harmonics and normalized cell history
doy = df.doy.values.astype(float)
for k in (1, 2):
    df[f"doy_sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
    df[f"doy_cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
df["cell_fire_count_prev_norm"] = df.cell_fire_count_prev / np.maximum(df.year - 2015, 1)

# weather 14-day aggregates and 7-day precipitation anomaly
w = pd.read_csv(DATA / "weather_irkutsk_daily.csv", parse_dates=["time"])
w["wind_ms"] = w.wind_speed_10m_mean / 3.6
w["vpd_kpa"] = 0.6108 * np.exp(17.27 * w.temperature_2m_mean / (w.temperature_2m_mean + 237.3)) * (
    1 - w.relative_humidity_2m_mean / 100)
w = w.sort_values(["point_lat", "point_lon", "time"]).reset_index(drop=True)
for (plat, plon), idx in w.groupby(["point_lat", "point_lon"]).groups.items():
    sub = w.loc[idx].sort_values("time")
    w.loc[sub.index, "vpd_max_14d"] = sub.vpd_kpa.rolling(14, min_periods=1).max().values
    w.loc[sub.index, "rhmin_14d"] = sub.relative_humidity_2m_mean.rolling(14, min_periods=1).min().values
    w.loc[sub.index, "tmax_14d"] = sub.temperature_2m_mean.rolling(14, min_periods=1).max().values
    w.loc[sub.index, "windmax_14d"] = sub.wind_ms.rolling(14, min_periods=1).max().values
    w.loc[sub.index, "precip_7d"] = sub.precipitation_sum.rolling(7, min_periods=1).sum().values
# climatological 7-day precipitation from 2021-2023
base = w[w.time.dt.year <= 2023].copy()
base["doy"] = base.time.dt.dayofyear
clim7 = base.groupby(["point_lat", "point_lon", "doy"]).precip_7d.mean().rename("precip_7d_clim").reset_index()
w["doy"] = w.time.dt.dayofyear
w = w.merge(clim7, on=["point_lat", "point_lon", "doy"], how="left")
w["precip_7d_ratio"] = (w.precip_7d + 0.5) / (w.precip_7d_clim + 0.5)
wsel = w[["point_lat", "point_lon", "time", "vpd_max_14d", "rhmin_14d", "tmax_14d", "windmax_14d", "precip_7d_ratio"]].rename(
    columns={"point_lat": "weather_lat", "point_lon": "weather_lon", "time": "date"})
df = df.merge(wsel, on=["weather_lat", "weather_lon", "date"], how="left")

new_cols = ["fire_10km_1d", "fire_10km_14d", "fire_20km_14d", "fire_5km_14d",
            "fire_10km_30d", "fire_20km_30d", "days_since_fire_5km", "days_since_fire_20km",
            "fire_prev_dist_30d", "isdm_5km_7d", "isdm_20km_1d", "isdm_20km_14d", "isdm_cand_5km_7d",
            "settlement_dist_mean_10km_pre2021", "settlement_dist_min_10km_pre2021",
            "n_fire_pre2021_10km", "dist_large_fire_pre2021",
            "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2", "cell_fire_count_prev_norm",
            "vpd_max_14d", "rhmin_14d", "tmax_14d", "windmax_14d", "precip_7d_ratio"]
assert df[new_cols].isna().sum().sum() == 0, df[new_cols].isna().sum()
df.to_csv(DATA / "starter_v4.csv", index=False)
print("saved v4", df.shape, "new", len(new_cols))
print(df[new_cols].describe().T[["mean", "std", "min", "max"]].round(2).to_string())
