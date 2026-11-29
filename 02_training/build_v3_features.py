"""Build starter_v3: leak-safe spatial, temporal and climatology features.

All new features use information strictly before the target date, except the
72-hour target which is a label (never a feature).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
CRS = "+proj=aea +lat_1=50 +lat_2=60 +lat_0=56 +lon_0=106 +datum=WGS84 +units=m +no_defs"
to_xy = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)

df = pd.read_csv(DATA / "starter_v2.csv", low_memory=False, parse_dates=["date"])
fires = pd.read_csv(DATA / "fire_points_irkutsk_2016_2025.csv", parse_dates=["det_date"])
fires = fires.dropna(subset=["lat", "lon"]).copy()
fires["date"] = fires.det_date.dt.normalize()
fires = fires.sort_values("date").reset_index(drop=True)
print("rows", len(df), "fires", len(fires))

fx, fy = to_xy.transform(fires.lon.values, fires.lat.values)
fxcell = np.floor(fx / 1000).astype(int)
fycell = np.floor(fy / 1000).astype(int)
fire_dates = fires.date.values.astype("datetime64[D]")
fire_xy = np.c_[fx, fy]
fire_tree = cKDTree(fire_xy)
fire_area = fires.area_total.fillna(0).values

# ---------------------------------------------------------------- cell histories
cell_fire = {}
for cx, cy, d in zip(fxcell, fycell, fire_dates):
    cell_fire.setdefault((cx, cy), []).append(d)
for key in cell_fire:
    cell_fire[key] = np.sort(np.array(cell_fire[key], dtype="datetime64[D]"))

pre2021 = fires[fires.date < pd.Timestamp("2021-01-01")]
pre_cell_count = pre2021.groupby([fxcell[fires.date < pd.Timestamp("2021-01-01")],
                                 fycell[fires.date < pd.Timestamp("2021-01-01")]]).size()
pre_cell_large = pre2021.assign(px=fxcell[pre2021.index], py=fycell[pre2021.index])
pre_cell_large = pre_cell_large[pre_cell_large.area_total > 100].groupby(["px", "py"]).size()
pre_cell_count = pre_cell_count.to_dict()
pre_cell_large = pre_cell_large.to_dict()

# distance to nearest historical fire before 2021, per unique cell
cells = df[["cell_x", "cell_y"]].drop_duplicates().copy()
qxy_cells = np.c_[cells.cell_x.values * 1000 + 500, cells.cell_y.values * 1000 + 500]
if len(pre2021):
    px, py = to_xy.transform(pre2021.lon.values, pre2021.lat.values)
    pre_tree = cKDTree(np.c_[px, py])
    dist_hist, _ = pre_tree.query(qxy_cells, k=1)
else:
    dist_hist = np.full(len(cells), 99.0)
cells["dist_hist_fire_pre2021"] = dist_hist / 1000
cells["cell_hist_fire_count_pre2021"] = [pre_cell_count.get((x, y), 0) for x, y in zip(cells.cell_x, cells.cell_y)]
cells["cell_hist_large_count_pre2021"] = [pre_cell_large.get((x, y), 0) for x, y in zip(cells.cell_x, cells.cell_y)]
df = df.merge(cells, on=["cell_x", "cell_y"], how="left")


def count_between(arr, start, end):
    """Count dates in [start, end)."""
    if arr is None:
        return 0
    return int(np.searchsorted(arr, end, "left") - np.searchsorted(arr, start, "left"))


# regional daily activity, used as a synoptic fire-weather proxy
day0 = np.datetime64("2016-01-01", "D")
ndays = (np.datetime64("2026-01-01", "D") - day0).astype(int)
daily = np.zeros(ndays + 2, dtype=np.int32)
for d in fire_dates:
    daily[(d - day0).astype(int)] += 1
cum = np.concatenate([[0], np.cumsum(daily)])

region_rows = []
for d in sorted(df.date.unique()):
    D = np.datetime64(d, "D")
    i = (D - day0).astype(int)
    region_rows.append({
        "date": d,
        "region_fire_1d": int(cum[i] - cum[max(i - 1, 0)]),
        "region_fire_3d": int(cum[i] - cum[max(i - 3, 0)]),
        "region_fire_7d": int(cum[i] - cum[max(i - 7, 0)]),
        "region_fire_14d": int(cum[i] - cum[max(i - 14, 0)]),
    })
region = pd.DataFrame(region_rows)

# climatology of regional activity from 2016-2020, by day of year
hist_daily = pd.DataFrame({"date": pd.date_range("2016-01-01", "2020-12-31"), "n": 0})
cnt = fires.groupby("date").size()
hist_daily["n"] = hist_daily.date.map(cnt).fillna(0).astype(int)
hist_daily["roll7"] = hist_daily.n.rolling(7, min_periods=1).sum()
hist_daily["roll1"] = hist_daily.n
hist_daily["doy"] = hist_daily.date.dt.dayofyear
region_clim = hist_daily.groupby("doy")[["roll1", "roll7"]].mean().rename(
    columns={"roll1": "region_fire_1d_clim", "roll7": "region_fire_7d_clim"}
)
region["doy"] = pd.to_datetime(region.date).dt.dayofyear
region = region.merge(region_clim, on="doy", how="left")
region["region_fire_1d_ratio"] = (region.region_fire_1d + 1) / (region.region_fire_1d_clim + 1)
region["region_fire_7d_ratio"] = (region.region_fire_7d + 1) / (region.region_fire_7d_clim + 1)
region = region.drop(columns=["doy"])
df = df.merge(region, on="date", how="left")

# ---------------------------------------------------------------- spatial/temporal fire features
FEATS = {
    "cell_fire_1d": [], "cell_fire_3d": [], "cell_fire_7d": [], "cell_fire_30d": [],
    "cell_fire_1y_prev": [], "days_since_cell_fire": [], "label_72h": [],
    "neighbor_fire_1d": [], "neighbor_fire_3d": [], "neighbor_fire_7d": [],
    "fire_prev_dist_1d": [], "fire_prev_dist_3d": [], "fire_prev_dist_14d": [],
}
qxy = np.c_[df.cell_x.values * 1000 + 500, df.cell_y.values * 1000 + 500]
ball = fire_tree.query_ball_point(qxy, 20000)

for row_i, (x, y, D, idx) in enumerate(zip(df.cell_x.values, df.cell_y.values,
                                            df.date.values.astype("datetime64[D]"), ball)):
    arr = cell_fire.get((x, y))
    FEATS["cell_fire_1d"].append(count_between(arr, D - 1, D))
    FEATS["cell_fire_3d"].append(count_between(arr, D - 3, D))
    FEATS["cell_fire_7d"].append(count_between(arr, D - 7, D))
    FEATS["cell_fire_30d"].append(count_between(arr, D - 30, D))
    FEATS["cell_fire_1y_prev"].append(count_between(arr, D - 365, D))
    a = np.searchsorted(arr, D, "left") if arr is not None else 0
    FEATS["days_since_cell_fire"].append(float((D - arr[a - 1]).astype(int)) if a > 0 else 9999.0)
    FEATS["label_72h"].append(int(count_between(arr, D, D + 3) > 0))

    n1 = n3 = n7 = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            na = cell_fire.get((x + dx, y + dy))
            n1 += count_between(na, D - 1, D)
            n3 += count_between(na, D - 3, D)
            n7 += count_between(na, D - 7, D)
    FEATS["neighbor_fire_1d"].append(n1)
    FEATS["neighbor_fire_3d"].append(n3)
    FEATS["neighbor_fire_7d"].append(n7)

    ix = np.asarray(idx, dtype=int)
    if len(ix):
        ds = fire_dates[ix]
        pts = fire_xy[ix]
        dist = np.sqrt(((pts[:, 0] - (x * 1000 + 500)) ** 2 + (pts[:, 1] - (y * 1000 + 500)) ** 2)) / 1000
        for win, key in ((1, "fire_prev_dist_1d"), (3, "fire_prev_dist_3d"), (14, "fire_prev_dist_14d")):
            mask = (ds >= D - win) & (ds < D)
            FEATS[key].append(float(dist[mask].min()) if mask.any() else 99.0)
    else:
        FEATS["fire_prev_dist_1d"].append(99.0)
        FEATS["fire_prev_dist_3d"].append(99.0)
        FEATS["fire_prev_dist_14d"].append(99.0)

for col, vals in FEATS.items():
    df[col] = vals
print("spatial fire features done")

# ---------------------------------------------------------------- weather climatology
w = pd.read_csv(DATA / "weather_irkutsk_daily.csv", parse_dates=["time"])
w["wind_ms"] = w.wind_speed_10m_mean / 3.6
w["vpd_kpa"] = 0.6108 * np.exp(17.27 * w.temperature_2m_mean / (w.temperature_2m_mean + 237.3)) * (
    1 - w.relative_humidity_2m_mean / 100
)
w["date"] = w.time
w["doy"] = w.time.dt.dayofyear
w["year"] = w.time.dt.year
w["month"] = w.time.dt.month
w["day"] = w.time.dt.day
w = w.sort_values(["point_lat", "point_lon", "time"]).reset_index(drop=True)

# days since >=3 mm rain
w["days_since_heavy_rain"] = 0
for (plat, plon), idx in w.groupby(["point_lat", "point_lon"]).groups.items():
    sub = w.loc[idx].sort_values("time")
    cnt = 0
    vals = []
    for p in sub.precipitation_sum.values:
        cnt = 0 if p >= 3 else cnt + 1
        vals.append(cnt)
    w.loc[sub.index, "days_since_heavy_rain"] = vals

# cumulative precipitation since 1 April, per point-year
w["after_apr1"] = (w.month > 4) | ((w.month == 4) & (w.day >= 1))
w["precip_season"] = np.where(w.after_apr1, w.precipitation_sum, 0.0)
w["cum_precip_apr1"] = w.groupby(["point_lat", "point_lon", "year"]).precip_season.cumsum()

base = w[w.year <= 2023].copy()
clim_cols = ["temperature_2m_mean", "relative_humidity_2m_mean", "vpd_kpa",
             "soil_moisture_0_to_7cm_mean", "precipitation_sum", "cum_precip_apr1"]
clim = base.groupby(["point_lat", "point_lon", "doy"])[clim_cols].mean().reset_index()
smooth_parts = []
for (plat, plon), g in clim.groupby(["point_lat", "point_lon"]):
    full = pd.DataFrame({"doy": range(1, 367)})
    full = full.merge(g, on="doy", how="left")
    full[["point_lat", "point_lon"]] = plat, plon
    for col in clim_cols:
        full[col] = full[col].interpolate(limit_direction="both")
        full[col] = full[col].rolling(15, center=True, min_periods=1).mean()
    smooth_parts.append(full)
clim = pd.concat(smooth_parts, ignore_index=True)
clim = clim.rename(columns={c: c + "_clim" for c in clim_cols})
w = w.merge(clim, on=["point_lat", "point_lon", "doy"], how="left")
w["t_anom_clim"] = w.temperature_2m_mean - w.temperature_2m_mean_clim
w["rh_anom_clim"] = w.relative_humidity_2m_mean - w.relative_humidity_2m_mean_clim
w["vpd_anom_clim"] = w.vpd_kpa - w.vpd_kpa_clim
w["soil_anom_clim"] = w.soil_moisture_0_to_7cm_mean - w.soil_moisture_0_to_7cm_mean_clim
w["cum_precip_anom"] = w.cum_precip_apr1 - w.cum_precip_apr1_clim

# Nesterov percentile against 2021-2023 at the same weather point
nes_base = df[df.year <= 2023].groupby(["weather_lat", "weather_lon"]).nesterov.apply(
    lambda s: np.sort(s.dropna().values)
)
nes_pctl = []
for lat, lon, val in zip(df.weather_lat.values, df.weather_lon.values, df.nesterov.values):
    arr = nes_base.get((lat, lon))
    if arr is None or len(arr) == 0 or pd.isna(val):
        nes_pctl.append(np.nan)
    else:
        nes_pctl.append(float(np.searchsorted(arr, val, "right") / len(arr)))
df["nesterov_pctl"] = nes_pctl

merge_cols = ["point_lat", "point_lon", "date", "days_since_heavy_rain",
              "t_anom_clim", "rh_anom_clim", "vpd_anom_clim", "soil_anom_clim",
              "cum_precip_anom", "cum_precip_apr1"]
wsel = w[merge_cols].rename(columns={"point_lat": "weather_lat", "point_lon": "weather_lon"})
df = df.merge(wsel, on=["weather_lat", "weather_lon", "date"], how="left")
print("weather climatology done, missing", df.t_anom_clim.isna().mean().round(4))

# ---------------------------------------------------------------- interactions and calendar
df["nesterov_x_wind"] = df.nesterov * df.windmax_7d
df["vpd_x_wind"] = df.vpd_max_7d * df.windmax_7d
df["days_since_rain_x_temp"] = df.days_since_rain * df.temperature_2m_mean
df["cum_precip_anom"] = df.cum_precip_anom.fillna(0)
df["dryness_deficit"] = np.maximum(0, -df.cum_precip_anom)

holidays = {(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8),
            (2, 23), (3, 8), (5, 1), (5, 9), (6, 12), (11, 4)}
df["is_public_holiday"] = [(m, d) in holidays for m, d in zip(df.month, df.date.dt.day)]
df["is_may_holiday"] = (df.month == 5) & (df.date.dt.day <= 11)
df["season_day"] = df.doy - 90  # days since 1 April
df["is_public_holiday"] = df.is_public_holiday.astype(int)
df["is_may_holiday"] = df.is_may_holiday.astype(int)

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
assert df[new_num].isna().sum().sum() == 0, df[new_num].isna().sum()
df.to_csv(DATA / "starter_v3.csv", index=False)
print("saved v3", df.shape, "new numeric", len(new_num))
print("72h positive rate:", df.label_72h.mean().round(3), "by split:")
print(df.groupby("split").label_72h.mean().round(3).to_string())
print(df[new_num].describe().T[["mean", "std", "min", "max"]].round(2).to_string())
