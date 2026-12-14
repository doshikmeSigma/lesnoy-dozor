import argparse
import datetime as dt
import json
import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_curve,
                             precision_score, recall_score, f1_score, fbeta_score)
from sklearn.model_selection import GroupKFold
from core.config import ARTIFACTS
from core import geo
from ml.blend import Blend
from ml import s17_viirs

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None

COMMON = dict(loss_function="Logloss", bootstrap_type="Bernoulli", subsample=0.8,
              rsm=0.9, thread_count=4, random_seed=42, verbose=0, allow_writing_files=False)
GRID = [dict(depth=6, learning_rate=0.03, iterations=1500, l2_leaf_reg=5.0),
        dict(depth=4, learning_rate=0.03, iterations=1500, l2_leaf_reg=3.0),
        dict(depth=8, learning_rate=0.02, iterations=2500, l2_leaf_reg=10.0),
        dict(depth=5, learning_rate=0.03, iterations=1500, l2_leaf_reg=3.0)]
OD_WAIT = 60
META = {"id", "x", "y", "fire", "date_base", "date_target", "year", "neg_type"}


def block_groups(df):
    x, y = geo.TO_LOCAL.transform(df.x.values, df.y.values)
    bx = np.floor(np.asarray(x) / 100000).astype(int)
    by = np.floor(np.asarray(y) / 100000).astype(int)
    return np.array([f"{a}_{b}" for a, b in zip(bx, by)])


def thr_f1(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(thr[int(np.argmax(f1))])


def metrics_at(y, p, thr):
    yh = (p >= thr).astype(int)
    return {"roc_auc": round(roc_auc_score(y, p), 4),
            "pr_auc": round(average_precision_score(y, p), 4),
            "thr": round(thr, 4),
            "precision": round(precision_score(y, yh, zero_division=0), 4),
            "recall": round(recall_score(y, yh, zero_division=0), 4),
            "f1": round(f1_score(y, yh, zero_division=0), 4),
            "f2": round(fbeta_score(y, yh, beta=2, zero_division=0), 4)}


def run_arm(X, y, itr, iva, ite, groups_work, label):
    Xw = np.vstack([X[itr], X[iva]])
    yw = np.concatenate([y[itr], y[iva]])
    res = []
    for cfg in GRID:
        cat = CatBoostClassifier(**COMMON, **cfg, eval_metric="PRAUC", od_type="Iter",
                                 od_wait=OD_WAIT, use_best_model=True)
        cat.fit(X[itr], y[itr], eval_set=(X[iva], y[iva]), verbose=False)
        vp = float(average_precision_score(y[iva], cat.predict_proba(X[iva])[:, 1]))
        bi = int(getattr(cat, "best_iteration_", cfg["iterations"] - 1)) + 1
        aps = []
        for tr2, va2 in GroupKFold(n_splits=3).split(Xw, yw, groups_work):
            m = CatBoostClassifier(**{**COMMON, **cfg, "iterations": bi})
            m.fit(Xw[tr2], yw[tr2], verbose=False)
            aps.append(average_precision_score(yw[va2], m.predict_proba(Xw[va2])[:, 1]))
        cv = float(np.mean(aps))
        res.append({"cfg": cfg, "cat": cat, "val_pr": vp, "cv_pr": cv, "best_iter": bi})
        print(f"    {label} depth={cfg['depth']} lr={cfg['learning_rate']} "
              f"valPR={vp:.4f} cvPR={cv:.4f}", flush=True)
    res.sort(key=lambda r: -r["cv_pr"])
    blend = Blend([r["cat"] for r in res])
    if FrozenEstimator is not None:
        cal = CalibratedClassifierCV(FrozenEstimator(blend), method="isotonic")
    else:
        cal = CalibratedClassifierCV(blend, method="isotonic", cv="prefit")
    cal.fit(X[iva], y[iva])
    thr = thr_f1(y[iva], cal.predict_proba(X[iva])[:, 1])
    p = cal.predict_proba(X[ite])[:, 1]
    met = metrics_at(y[ite], p, thr)
    print(f"  {label}: topValPR={[round(r['val_pr'], 4) for r in res]} iter={res[0]['best_iter']} "
          f"ROC={met['roc_auc']} PR={met['pr_auc']} thr={met['thr']} "
          f"precision={met['precision']} recall={met['recall']} f1={met['f1']} f2={met['f2']}", flush=True)
    return {"metrics": met,
            "members": [{"cfg": r["cfg"], "val_pr": round(r["val_pr"], 4),
                         "cv_pr": round(r["cv_pr"], 4)} for r in res]}, res[0]["cat"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=0, choices=[0, 24, 48, 72])
    a = ap.parse_args()
    idx = s17_viirs.ViirsIndex(s17_viirs.load_points())
    report = {"started_at": dt.datetime.now().isoformat(timespec="seconds"),
              "viirs_features": s17_viirs.VIIRS_FEATURES,
              "history_cutoff": "строго < date_base",
              "horizons": {}}
    t0 = time.time()
    horizons = [(1, 24), (2, 48), (3, 72)] if not a.horizon else [(a.horizon // 24, a.horizon)]
    for h, hours in horizons:
        df = pd.read_parquet(ARTIFACTS / f"dataset_{h}d.parquet")
        base_cols = [c for c in df.columns if c not in META]
        ty = int(df.year.max())
        vy = ty - 1
        itr = np.where(df.year.values < vy)[0]
        iva = np.where(df.year.values == vy)[0]
        ite = np.where(df.year.values == ty)[0]
        y = df.fire.values.astype(int)
        gw = block_groups(df.iloc[np.concatenate([itr, iva])])
        xy = np.column_stack(geo.TO_LOCAL.transform(df.x.values, df.y.values))
        vf = idx.at_points(xy, df.date_base.values)
        F = np.column_stack([vf[k] for k in s17_viirs.VIIRS_FEATURES]).astype(np.float32)
        Xb = df[base_cols].values.astype(np.float32)
        Xf = np.column_stack([Xb, F])
        print(f"{hours} ч: base={Xb.shape[1]} признаков, +VIIRS={Xf.shape[1]}, "
              f"train={len(itr)} val={len(iva)} test={len(ite)}, блоков {len(set(gw))}", flush=True)
        base, _ = run_arm(Xb, y, itr, iva, ite, gw, "base")
        plus, best_cat = run_arm(Xf, y, itr, iva, ite, gw, "+VIIRS")
        names = base_cols + s17_viirs.VIIRS_FEATURES
        imp = best_cat.get_feature_importance()
        order = np.argsort(-imp)[:12]
        top_imp = [{"feature": names[j], "importance": round(float(imp[j]), 2)} for j in order]
        delta = {k: round(plus["metrics"][k] - base["metrics"][k], 4)
                 for k in ("pr_auc", "f1", "f2", "precision", "recall")}
        report["horizons"][str(hours)] = {"base": base, "viirs": plus, "delta": delta,
                                          "top_importances": top_imp}
        print(f"  Δ(+VIIRS−base): PR={delta['pr_auc']:+} f1={delta['f1']:+} "
              f"recall={delta['recall']:+} precision={delta['precision']:+}", flush=True)
        print("  Топ признаков (+VIIRS):",
              ", ".join(f"{r['feature']}={r['importance']}" for r in top_imp[:8]), flush=True)
        (ARTIFACTS / "viirs_experiment.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    hs = report["horizons"]
    df1 = float(np.mean([hs[k]["delta"]["f1"] for k in hs]))
    dpr = float(np.mean([hs[k]["delta"]["pr_auc"] for k in hs]))
    rec_ok = all(hs[k]["viirs"]["metrics"]["recall"] >= 0.7 for k in hs)
    report["verdict"] = {"mean_delta_f1": round(df1, 4), "mean_delta_pr": round(dpr, 4),
                         "recall_ok": rec_ok,
                         "integrate": bool(df1 >= 0.005 or (dpr >= 0.005 and df1 >= 0))}
    (ARTIFACTS / "viirs_experiment.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nИтог: средний Δf1={df1:+.4f}, ΔPR={dpr:+.4f}, recall>=0.7: {rec_ok}")
    print("ВЕРДИКТ:", "есть сигнал — интегрируем в бой" if report["verdict"]["integrate"]
          else "прироста нет — остаёмся на текущих признаках")
    print("Отчёт:", ARTIFACTS / "viirs_experiment.json")
    print(f"Время: {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()