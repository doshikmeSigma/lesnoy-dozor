import argparse
import datetime as dt
import json
import math
import numpy as np
import joblib
from scipy.spatial import cKDTree
from shapely.geometry import shape
from core.config import ARTIFACTS, FEATURES, AGG_KEYS
from core import geo, grid, climate
from ml.features_hist import HistIndex, HIST_FEATURES
from backend.app.services.risk import build_static


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=24, choices=[24, 48, 72])
    ap.add_argument("--district", type=int, required=True)
    ap.add_argument("--res", type=float, default=0.0045)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    A = ap.parse_args()
    cube = climate.load_cube()
    end_date = dt.date.today() + dt.timedelta(days=A.horizon // 24)
    base_date = end_date - dt.timedelta(days=A.horizon // 24)
    fc = climate.forecast_daily_from_weather(cube, [A.district])
    agg_pts = climate.aggregates(cube, end_date, forecast=fc)
    districts = {f["properties"]["id"]: f for f in geo.load_districts()}
    f = districts[A.district]
    tr, w, h, b = grid.grid_for(shape(f["geometry"]).bounds, A.res)
    static = build_static(f, tr, (h, w), A.res)
    valid = np.isfinite(static["elev"])
    rows = np.argwhere(valid)
    rng = np.random.default_rng(A.seed)
    pick = rows[rng.choice(len(rows), min(A.n, len(rows)), replace=False)]
    r, c = pick[:, 0], pick[:, 1]
    lon = tr.c + (c + 0.5) * tr.a
    lat = tr.f + (r + 0.5) * tr.e
    idx, wts = climate._interp_weights(cube["lats"], cube["lons"], lon, lat)
    agg_new = {k: (agg_pts[k][idx] * wts).sum(axis=1).astype(np.float32) for k in AGG_KEYS}
    xy = climate.cube_xy(cube)
    scale = math.cos(math.radians(tr.f + tr.e * h / 2))
    tree = cKDTree(np.column_stack([xy[:, 0] * scale, xy[:, 1]]))
    d, ii = tree.query(np.column_stack([lon * scale, lat]), k=min(4, len(xy)))
    d = np.maximum(d, 1e-9)
    iw = 1.0 / d ** 2
    agg_old = {k: ((agg_pts[k].astype(np.float64)[ii] * iw).sum(1) / iw.sum(1)).astype(np.float32)
               for k in AGG_KEYS}
    hist = HistIndex.load()
    xv, yv = geo.TO_LOCAL.transform(lon, lat)
    hv = hist.at_points(np.column_stack([xv, yv]),
                        np.full(len(pick), np.datetime64(str(base_date), "D")))
    month = np.full(len(pick), end_date.month, np.float32)

    def assemble(agg):
        cols = [month]
        for k in FEATURES[1:]:
            if k in AGG_KEYS:
                cols.append(agg[k])
            elif k in HIST_FEATURES:
                cols.append(hv[k])
            else:
                cols.append(static[k][r, c])
        return np.ascontiguousarray(np.column_stack(cols), np.float32)

    X_old = assemble(agg_old)
    X_new = assemble(agg_new)
    model = joblib.load(ARTIFACTS / f"model_{A.horizon}_cat.joblib")
    p_old = model.predict_proba(X_old)[:, 1]
    p_new = model.predict_proba(X_new)[:, 1]
    dprob = np.abs(p_old - p_new)
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    thr = metrics["horizons"][str(A.horizon)]["decision_threshold"]
    rep = {"horizon": A.horizon, "district": A.district, "n": int(len(pick)),
           "max_dprob": float(dprob.max()), "mean_dprob": float(dprob.mean()),
           "p99_dprob": float(np.quantile(dprob, 0.99)),
           "class_changes": int(((p_old >= thr) != (p_new >= thr)).sum()),
           "corr": float(np.corrcoef(p_old, p_new)[0, 1])}
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()