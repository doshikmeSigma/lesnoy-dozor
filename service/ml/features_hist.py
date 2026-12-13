import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from core.config import FIRES, TRAINING_DATA
from core import geo

HIST_FEATURES = ["prev_fire_dist_km", "fire_n10km_30d", "fire_n10km_365d", "days_since_fire_10km",
                 "isdm_prev_dist_km", "isdm_dist_7d", "isdm_n10km_7d", "isdm_n10km_30d",
                 "fire_n5km_30d", "fire_n5km_365d", "fire_n20km_30d", "fire_n20km_365d",
                 "isdm_n5km_7d", "isdm_n5km_30d", "isdm_n20km_7d", "isdm_n20km_30d"]
EXTRA_RADII = (5000.0, 20000.0)

def _defaults(n, prefix, cw, nw, cap):
    out = {f"{prefix}_prev_dist_km": np.full(n, cap, np.float32),
           f"{prefix}_days_since_10km": np.full(n, 9999.0, np.float32)}
    for w in cw:
        out[f"{prefix}_n10km_{w}d"] = np.zeros(n, np.float32)
    for w in nw:
        out[f"{prefix}_dist_{w}d"] = np.full(n, cap, np.float32)
    return out

def _at_points(qxy, qbase, sxy, sd, prefix, cw=(30, 365), nw=(), cap=99.0, r=10000.0):
    n = len(qxy)
    out = _defaults(n, prefix, cw, nw, cap)
    if len(sxy) == 0:
        return out
    tree = cKDTree(qxy)
    qbi = qbase.astype("datetime64[D]").astype(np.int64)
    sdi = sd.astype("datetime64[D]").astype(np.int64)
    dprev = out[f"{prefix}_prev_dist_km"]
    dnear = {w: out[f"{prefix}_dist_{w}d"] for w in nw}
    for j, cells in enumerate(tree.query_ball_point(sxy, cap * 1000.0)):
        if not len(cells):
            continue
        c = np.asarray(cells, np.int64)
        age = qbi[c] - sdi[j]
        m = age > 0
        if not m.any():
            continue
        cc, aa = c[m], age[m]
        d = (np.hypot(qxy[cc, 0] - sxy[j, 0], qxy[cc, 1] - sxy[j, 1]) / 1000.0).astype(np.float32)
        dprev[cc] = np.minimum(dprev[cc], d)
        for w in nw:
            mw = aa <= w
            if mw.any():
                dnear[w][cc[mw]] = np.minimum(dnear[w][cc[mw]], d[mw])
    ds = out[f"{prefix}_days_since_10km"]
    cnt = {w: out[f"{prefix}_n10km_{w}d"] for w in cw}
    for j, cells in enumerate(tree.query_ball_point(sxy, r)):
        if not len(cells):
            continue
        c = np.asarray(cells, np.int64)
        age = qbi[c] - sdi[j]
        m = age > 0
        if not m.any():
            continue
        cc, aa = c[m], age[m]
        ds[cc] = np.minimum(ds[cc], aa.astype(np.float32))
        for w in cw:
            mw = aa <= w
            if mw.any():
                cnt[w][cc[mw]] += 1.0
    return out

def _counts_points(qxy, qbase, sxy, sd, prefix, radii, cw):
    n = len(qxy)
    out = {f"{prefix}_n{int(r // 1000)}km_{w}d": np.zeros(n, np.float32) for r in radii for w in cw}
    if len(sxy) == 0 or n == 0:
        return out
    tree = cKDTree(qxy)
    qbi = qbase.astype("datetime64[D]").astype(np.int64)
    sdi = sd.astype("datetime64[D]").astype(np.int64)
    for j, cells in enumerate(tree.query_ball_point(sxy, max(radii))):
        if not len(cells):
            continue
        c = np.asarray(cells, np.int64)
        age = qbi[c] - sdi[j]
        m = age > 0
        if not m.any():
            continue
        cc, aa = c[m], age[m]
        d = np.hypot(qxy[cc, 0] - sxy[j, 0], qxy[cc, 1] - sxy[j, 1])
        for r in radii:
            mr = d <= r
            if not mr.any():
                continue
            ccr, aar = cc[mr], aa[mr]
            for w in cw:
                mw = aar <= w
                if mw.any():
                    out[f"{prefix}_n{int(r // 1000)}km_{w}d"][ccr[mw]] += 1.0
    return out

def _grid_ctx(bi, sxy, sd, nw):
    sdi = sd.astype("datetime64[D]").astype(np.int64)
    past = sdi < bi
    pxy = sxy[past]
    ctx = {"bi": bi, "pdi": sdi[past], "pxy": pxy,
           "tree": cKDTree(pxy) if len(pxy) else None, "win": {}}
    for w in nw:
        m = (sdi >= bi - w) & past
        ctx["win"][w] = cKDTree(sxy[m]) if m.any() else None
    return ctx

def _at_grid_ctx(qxy, ctx, prefix, cw, nw, cap, r):
    n = len(qxy)
    out = _defaults(n, prefix, cw, nw, cap)
    st = ctx["tree"]
    if st is None or n == 0:
        return out
    d, _ = st.query(qxy, k=1)
    out[f"{prefix}_prev_dist_km"] = np.minimum(d / 1000.0, cap).astype(np.float32)
    for w in nw:
        t = ctx["win"].get(w)
        if t is not None:
            d, _ = t.query(qxy, k=1)
            out[f"{prefix}_dist_{w}d"] = np.minimum(d / 1000.0, cap).astype(np.float32)
    mat = cKDTree(qxy).sparse_distance_matrix(st, r, output_type="coo_matrix")
    rows = mat.row.astype(np.int64)
    age = (ctx["bi"] - ctx["pdi"][mat.col]).astype(np.float32)
    np.minimum.at(out[f"{prefix}_days_since_10km"], rows, age)
    for w in cw:
        out[f"{prefix}_n10km_{w}d"] = np.bincount(rows[age <= w], minlength=n).astype(np.float32)
    return out

def _counts_grid(qxy, ctx, prefix, radii, cw):
    n = len(qxy)
    out = {f"{prefix}_n{int(r // 1000)}km_{w}d": np.zeros(n, np.float32) for r in radii for w in cw}
    st = ctx["tree"]
    if st is None or n == 0:
        return out
    mat = cKDTree(qxy).sparse_distance_matrix(st, max(radii), output_type="coo_matrix")
    rows = mat.row.astype(np.int64)
    cols = mat.col.astype(np.int64)
    d = np.hypot(qxy[rows, 0] - ctx["pxy"][cols, 0], qxy[rows, 1] - ctx["pxy"][cols, 1])
    age = ctx["bi"] - ctx["pdi"][cols]
    for r in radii:
        mr = d <= r
        if not mr.any():
            continue
        rr, aa = rows[mr], age[mr]
        for w in cw:
            out[f"{prefix}_n{int(r // 1000)}km_{w}d"] = np.bincount(rr[aa <= w], minlength=n).astype(np.float32)
    return out

class HistIndex:
    def __init__(self, fxy, fdates, ixy, idates):
        self.fxy = fxy
        self.fdates = fdates
        self.ixy = ixy
        self.idates = idates
        self._gc = {}

    @classmethod
    def load(cls):
        feats = geo.load_json(FIRES / "points.geojson")["features"]
        lon = np.array([f["geometry"]["coordinates"][0] for f in feats])
        lat = np.array([f["geometry"]["coordinates"][1] for f in feats])
        fx, fy = geo.TO_LOCAL.transform(lon, lat)
        fxy = np.column_stack([fx, fy])
        fd = np.array([f["properties"]["date"] for f in feats], dtype="datetime64[D]")
        o = np.argsort(fd)
        fxy, fd = fxy[o], fd[o]
        ixy = np.empty((0, 2))
        idt = np.empty(0, dtype="datetime64[D]")
        p = TRAINING_DATA / "isdm_irkutsk_2016_2025.csv"
        if p.exists():
            isdm = pd.read_csv(p, parse_dates=["first_date"]).dropna(subset=["lat", "lon"])
            isdm = isdm[isdm.first_date.dt.year.between(2016, 2025)]
            ix, iy = geo.TO_LOCAL.transform(isdm.lon.values, isdm.lat.values)
            ixy = np.column_stack([ix, iy])
            idt = isdm.first_date.dt.normalize().values.astype("datetime64[D]")
            o = np.argsort(idt)
            ixy, idt = ixy[o], idt[o]
        else:
            print("ISDM not found, isdm features default")
        return cls(fxy, fd, ixy, idt)

    def _merge(self, fo, io):
        return {"prev_fire_dist_km": fo["fire_prev_dist_km"],
                "fire_n10km_30d": fo["fire_n10km_30d"],
                "fire_n10km_365d": fo["fire_n10km_365d"],
                "days_since_fire_10km": fo["fire_days_since_10km"],
                "isdm_prev_dist_km": io["isdm_prev_dist_km"],
                "isdm_dist_7d": io["isdm_dist_7d"],
                "isdm_n10km_7d": io["isdm_n10km_7d"],
                "isdm_n10km_30d": io["isdm_n10km_30d"]}

    def at_points(self, xy, base_dates):
        base_dates = np.asarray(base_dates, dtype="datetime64[D]")
        fo = _at_points(xy, base_dates, self.fxy, self.fdates, "fire", (30, 365))
        io = _at_points(xy, base_dates, self.ixy, self.idates, "isdm", (7, 30), nw=(7,))
        out = self._merge(fo, io)
        out.update(_counts_points(xy, base_dates, self.fxy, self.fdates, "fire", EXTRA_RADII, (30, 365)))
        out.update(_counts_points(xy, base_dates, self.ixy, self.idates, "isdm", EXTRA_RADII, (7, 30)))
        return out

    def grid_ctx(self, base):
        bi = int(np.datetime64(str(base), "D").astype(np.int64))
        c = self._gc.get(bi)
        if c is None:
            c = {"fire": _grid_ctx(bi, self.fxy, self.fdates, ()),
                 "isdm": _grid_ctx(bi, self.ixy, self.idates, (7,))}
            self._gc[bi] = c
        return c

    def at_grid(self, xy, base):
        c = self.grid_ctx(base)
        fo = _at_grid_ctx(xy, c["fire"], "fire", (30, 365), (), 99.0, 10000.0)
        io = _at_grid_ctx(xy, c["isdm"], "isdm", (7, 30), (7,), 99.0, 10000.0)
        out = self._merge(fo, io)
        out.update(_counts_grid(xy, c["fire"], "fire", EXTRA_RADII, (30, 365)))
        out.update(_counts_grid(xy, c["isdm"], "isdm", EXTRA_RADII, (7, 30)))
        return out