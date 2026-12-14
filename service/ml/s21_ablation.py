import argparse
import json
import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, f1_score, recall_score, precision_score
from core.config import ARTIFACTS, FEATURES, AGG_KEYS, CAL_FEATURES
from ml.features_hist import HIST_FEATURES

CFG = dict(loss_function="Logloss", bootstrap_type="Bernoulli", subsample=0.8, rsm=0.9,
           thread_count=4, random_seed=42, verbose=0, allow_writing_files=False,
           depth=6, learning_rate=0.03, iterations=700, l2_leaf_reg=5.0)
GROUPS = {
    "climate": list(AGG_KEYS),
    "history": list(HIST_FEATURES),
    "landcover": [k for k in FEATURES if k.startswith("lc_")],
    "static": ["dist_settl", "pop_near", "dist_road", "dist_water", "dist_forest",
               "dist_power", "dist_rail", "elev", "slope", "aspect", "zone"],
    "calendar": list(CAL_FEATURES),
    "month": ["month"],
}


def thr_f1(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(thr[int(np.argmax(f1))])


def run(Xtr, ytr, Xva, yva, Xte, yte):
    t0 = time.perf_counter()
    m = CatBoostClassifier(**CFG)
    m.fit(Xtr, ytr, verbose=False)
    t_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    pv = m.predict_proba(Xva)[:, 1]
    pt = m.predict_proba(Xte)[:, 1]
    t_infer = time.perf_counter() - t0
    thr = thr_f1(yva, pv)
    yh = (pt >= thr).astype(int)
    return {"pr": round(float(average_precision_score(yte, pt)), 4),
            "f1": round(float(f1_score(yte, yh, zero_division=0)), 4),
            "recall": round(float(recall_score(yte, yh, zero_division=0)), 4),
            "precision": round(float(precision_score(yte, yh, zero_division=0)), 4),
            "train_s": round(t_train, 1), "infer_s": round(t_infer, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=24, choices=[24, 48, 72])
    a = ap.parse_args()
    df = pd.read_parquet(ARTIFACTS / f"dataset_{a.horizon // 24}d.parquet")
    ty = int(df.year.max()); vy = ty - 1
    tr = df[df.year < vy]; va = df[df.year == vy]; te = df[df.year == ty]
    ytr, yva, yte = tr.fire.values, va.fire.values, te.fire.values
    cols = [c for c in FEATURES if c in df.columns]
    base = run(tr[cols].values, ytr, va[cols].values, yva, te[cols].values, yte)
    print(f"base ({len(cols)} признаков): {base}", flush=True)
    results = {"base": base, "drop": {}}
    for name, g in GROUPS.items():
        keep = [c for c in cols if c not in g]
        if not keep:
            continue
        r = run(tr[keep].values, ytr, va[keep].values, yva, te[keep].values, yte)
        r["d_f1"] = round(r["f1"] - base["f1"], 4)
        r["d_pr"] = round(r["pr"] - base["pr"], 4)
        results["drop"][name] = r
        print(f"drop {name:10s} (-{len(g)}): f1={r['f1']} Δf1={r['d_f1']:+} ΔPR={r['d_pr']:+} "
              f"train={r['train_s']}s infer={r['infer_s']}s", flush=True)
    (ARTIFACTS / f"ablation_{a.horizon}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Сохранено:", ARTIFACTS / f"ablation_{a.horizon}.json")


if __name__ == "__main__":
    main()