import datetime as dt
import numpy as np
import pandas as pd
from shapely.geometry import Point, mapping, shape
from shapely.prepared import prep
from core.config import FIRES, TRAINING_DATA
from core import geo

def circle_equal_area(lon, lat, area_ha):
    r = max(150.0, float(np.sqrt(max(area_ha, 0.05) * 10000 / np.pi)))
    x, y = geo.TO_LOCAL.transform(lon, lat)
    poly = Point(x, y).buffer(r, resolution=12)
    ll = geo.shp_transform(lambda x, y, z=None: geo.TO_LL.transform(x, y), poly)
    return mapping(ll)

def main():
    csv = TRAINING_DATA / "fire_points_irkutsk_2016_2025.csv"
    districts = geo.load_districts()
    preps = [(f["properties"]["id"], prep(shape(f["geometry"])), f["properties"]["name"]) for f in districts]
    if csv.exists():
        df = pd.read_csv(csv, parse_dates=["det_date"]).dropna(subset=["lat", "lon", "det_date"])
        df = df[(df.lat.between(50, 65)) & (df.lon.between(95, 120))]
        if "area_total" not in df:
            df["area_total"] = 5.0
        df["area_total"] = pd.to_numeric(df.area_total, errors="coerce").fillna(1.0).clip(lower=0.05)
        get = lambda r, k, d=None: r.get(k, d) if pd.notna(r.get(k, np.nan)) else d
        recs = [(r["det_date"].date(), float(r["lat"]), float(r["lon"]), float(r["area_total"]),
                 get(r, "lesnichestvo"), get(r, "aviation_zone"), get(r, "det_method"))
                for r in df.to_dict("records")]
    else:
        print("ВНИМАНИЕ: реестр не найден, генерирую демо-пожары")
        rng = np.random.default_rng(7)
        b = shape(geo.load_region()["geometry"]).bounds
        recs = []
        for i in range(2500):
            y = int(rng.choice([2019, 2020, 2021, 2022, 2023, 2024, 2025]))
            m = int(rng.choice([4, 5, 5, 6, 6, 6, 7, 7, 8, 9]))
            d = int(rng.integers(1, 28))
            recs.append((dt.date(y, m, d), rng.uniform(b[1] + 0.2, b[3] - 0.2),
                         rng.uniform(b[0] + 0.2, b[2] - 0.2), float(rng.lognormal(3, 1.5)),
                         None, None, "демо"))
    pts, burned = [], []
    for i, (date, lat, lon, area, les, avz, det) in enumerate(recs):
        did = geo.find_district(lon, lat, districts, preps)
        props = {"id": i, "date": str(date), "year": date.year, "month": date.month, "day": date.day,
                 "area_ha": round(area, 2), "lesnichestvo": les, "aviation_zone": avz,
                 "det_method": det, "district_id": did}
        pts.append({"type": "Feature", "properties": props, "geometry": mapping(Point(lon, lat))})
        days = int(min(30, 1 + area / 300))
        means = ("авиация + наземные силы" if area > 1000 else
                 "наземная команда" if area > 100 else "патрульная группа") + " (оценка)"
        bprops = {"id": i, "date_start": str(date), "area_ha": round(area, 2),
                  "days": days, "means": means, "district_id": did,
                  "note": "полигон — круг равной площади, оценка"}
        burned.append({"type": "Feature", "properties": bprops,
                       "geometry": circle_equal_area(lon, lat, area)})
    geo.save_json(FIRES / "points.geojson", {"type": "FeatureCollection", "features": pts})
    geo.save_json(FIRES / "burned.geojson", {"type": "FeatureCollection", "features": burned})
    print(f"Пожаров: {len(pts)} (точки + полигоны выгорания)")

if __name__ == "__main__":
    import time
    _t = time.time()
    main()
    print(f"Время: {time.time() - _t:.0f} с")