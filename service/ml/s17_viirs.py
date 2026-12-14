import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from core.config import DATA
from core import geo

RAW = DATA / "fires" / "viirs" / "raw"
CACHE = DATA / "fires" / "viirs" / "viirs.npz"
VIIRS_FEATURES = ["viirs_prev_dist_km", "viirs_dist_7d", "viirs_dist_30d",
                  "viirs_n10km_7d", "viirs_n10km_30d", "viirs_n5km_7d",
                  "viirs_frp10km_30d", "viirs_days_since_10km"]


def load_points(force=False):
    files = sorted(RAW.glob("*.csv"))
    if not files:
        raise RuntimeError(f"Нет CSV в {RAW}: python -m ml.download_viirs")
    if CACHE.exists() and not force:
        mt = CACHE.stat().st_mtime
        if all(mt > f.stat().st_mtime for f in files):
            with np.load(CACHE, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
    t0 = time.time()
    parts = []
    for f in files:
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        if df.empty or "latitude" not in df.columns:
            continue
        parts.append(df)
    if not parts:
        raise RuntimeError("Все CSV пустые")
    df = pd.concat(parts, ignore_index=True)
    df["acq_date"] = pd.to_datetime(df["acq_date"]).dt.normalize()
    if "confidence" in df.columns:
        c = df["confidence"]
        if c.dtype.kind in "if":
            df = df[c >= 30]
        else:
            df = df[~c.astype(str).str.lower().isin(["l", "low"])]
    df = df.dropna(subset=["latitude", "longitude"])
    df["frp"] = pd.to_numeric(df.get("frp"), errors="coerce").fillna(0.0)
    df["lat_r"] = df["latitude"].round(3)
    df["lon_r"] = df["longitude"].round(3)
    df = df.sort_values("frp", ascending=False).drop_duplicates(["lat_r", "lon_r", "acq_date"])
    df = df.sort_values("acq_date").reset_index(drop=True)
    x, y = geo.TO_LOCAL.transform(df.longitude.values, df.latitude.values)
    out = {"xy": np.column_stack([x, y]).astype(np.float64),
           "dates": df.acq_date.values.astype("datetime64[D]"),
           "frp": df.frp.values.astype(np.float32)}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    print(f"VIIRS: {len(df)} детекций, {out['dates'][0]}..{out['dates'][-1]}, "
          f"{time.time() - t0:.0f} с")
    return out


class ViirsIndex:
    def __init__(self, pts):
        self.xy = pts["xy"]
        self.frp = pts["frp"]
        self.di = pts["dates"].astype(np.int64)
        uniq = np.unique(self.di)
        lo = np.searchsorted(self.di, uniq, "left")
        hi = np.searchsorted(self.di, uniq, "right")
        self.day = {}
        for k, d in enumerate(uniq):
            sl = slice(lo[k], hi[k])
            xy = self.xy[sl]
            self.day[int(d)] = (xy, self.frp[sl], cKDTree(xy))

    def at_points(self, xy, base_dates):
        n = len(xy)
        bd = np.asarray(base_dates, dtype="datetime64[D]").astype(np.int64)
        out = {k: np.full(n, 99.0, np.float32)
               for k in ("viirs_prev_dist_km", "viirs_dist_7d", "viirs_dist_30d")}
        out["viirs_days_since_10km"] = np.full(n, 9999.0, np.float32)
        for k in ("viirs_n10km_7d", "viirs_n10km_30d", "viirs_n5km_7d", "viirs_frp10km_30d"):
            out[k] = np.zeros(n, np.float32)
        uniq = np.unique(bd)
        for n_done, bi in enumerate(uniq, 1):
            sel = np.where(bd == bi)[0]
            q = xy[sel]
            for age in range(1, 366):
                day = self.day.get(int(bi) - age)
                if day is None:
                    continue
                dxy, dfrp, tree = day
                cells = tree.query_ball_point(q, 10000.0)
                for i, cc in enumerate(cells):
                    if not len(cc):
                        continue
                    gi = sel[i]
                    cc = np.asarray(cc, int)
                    dist = np.hypot(q[i, 0] - dxy[cc, 0], q[i, 1] - dxy[cc, 1]) / 1000.0
                    dmin = float(dist.min())
                    if age <= 30:
                        out["viirs_dist_30d"][gi] = min(out["viirs_dist_30d"][gi], dmin)
                        out["viirs_n10km_30d"][gi] += len(cc)
                        out["viirs_frp10km_30d"][gi] += float(dfrp[cc].sum())
                        if age <= 7:
                            out["viirs_dist_7d"][gi] = min(out["viirs_dist_7d"][gi], dmin)
                            out["viirs_n10km_7d"][gi] += len(cc)
                            out["viirs_n5km_7d"][gi] += int((dist <= 5.0).sum())
                    out["viirs_prev_dist_km"][gi] = min(out["viirs_prev_dist_km"][gi], dmin)
                    if out["viirs_days_since_10km"][gi] == 9999.0:
                        out["viirs_days_since_10km"][gi] = age
            if n_done % 200 == 0:
                print(f"    VIIRS {n_done}/{len(uniq)}", flush=True)
        return out


def main():
    pts = load_points()
    idx = ViirsIndex(pts)
    years = pts["dates"].astype("datetime64[Y]").astype(int) + 1970
    for y in range(2015, 2026):
        print(f"  {y}: {int((years == y).sum())} детекций")
    xy = np.column_stack(geo.TO_LOCAL.transform(np.array([104.3]), np.array([52.3])))
    f = idx.at_points(xy, np.array(["2019-07-15"], dtype="datetime64[D]"))
    print("Контроль Иркутск 2019-07-15:", {k: round(float(v[0]), 3) for k, v in f.items()})


if __name__ == "__main__":
    main()