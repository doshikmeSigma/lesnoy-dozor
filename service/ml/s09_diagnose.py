import joblib
import numpy as np
import pandas as pd
from core.config import ARTIFACTS, FEATURES


def main():
    df = pd.read_parquet(ARTIFACTS / "dataset_1d.parquet")
    ty = int(df.year.max())
    te = df[df.year == ty].reset_index(drop=True)
    m = joblib.load(ARTIFACTS / "model_24_cat.joblib")
    p = m.predict_proba(te[FEATURES].values)[:, 1]
    y = te.fire.values
    order = np.argsort(-p)
    tops = {}
    for b in (0.1, 0.3, 0.5):
        k = max(1, int(len(p) * b))
        top = np.zeros(len(p), bool)
        top[order[:k]] = True
        tops[b] = top
        print(f"recall@{int(b * 100)}% = {top[y == 1].mean():.4f}")
    top30 = tops[0.3]
    pos = te[y == 1].copy()
    pos["caught"] = top30[y == 1]
    feats = ["dist_forest", "dist_road", "dist_settl", "dist_water", "elev", "slope",
             "prev_fire_dist_km", "fire_n10km_365d", "isdm_prev_dist_km", "isdm_n10km_30d", "month"]
    print("\nпризнак | пойманные median | пропущенные median")
    for f in feats:
        a = pos.loc[pos.caught, f].median()
        b = pos.loc[~pos.caught, f].median()
        print(f"{f}: {a:.3f} | {b:.3f}")

    def strat(name, series):
        g = pos.groupby(series, observed=True)["caught"].agg(["mean", "count"])
        print(f"\nrecall@30% по {name}")
        print(g.round(3).to_string())

    strat("dist_forest==0", pos.dist_forest <= 0.001)
    strat("prev_fire_dist<10", pos.prev_fire_dist_km < 10)
    strat("fire_n10km_365d>0", pos.fire_n10km_365d > 0)
    strat("dist_road quartile", pd.qcut(pos.dist_road, 4, duplicates="drop"))
    strat("month", pos.month)


if __name__ == "__main__":
    main()