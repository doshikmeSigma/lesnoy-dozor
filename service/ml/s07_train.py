import argparse
import datetime as dt
import json
import time
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             precision_score, recall_score, f1_score, fbeta_score,
                             brier_score_loss, precision_recall_curve)
from core.config import ARTIFACTS, FEATURES, RISK_LOW, RISK_HIGH
from ml.blend import Blend

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None

COMMON = dict(loss_function="Logloss", bootstrap_type="Bernoulli", subsample=0.8,
              rsm=0.9, thread_count=4, random_seed=42, verbose=0,
              allow_writing_files=False)
GRID = [dict(depth=4, learning_rate=0.03, iterations=1500, l2_leaf_reg=3.0),
        dict(depth=5, learning_rate=0.03, iterations=1500, l2_leaf_reg=3.0),
        dict(depth=6, learning_rate=0.03, iterations=1500, l2_leaf_reg=5.0),
        dict(depth=7, learning_rate=0.03, iterations=1500, l2_leaf_reg=5.0),
        dict(depth=4, learning_rate=0.02, iterations=2500, l2_leaf_reg=3.0),
        dict(depth=6, learning_rate=0.02, iterations=2500, l2_leaf_reg=5.0),
        dict(depth=8, learning_rate=0.03, iterations=1500, l2_leaf_reg=8.0),
        dict(depth=6, learning_rate=0.05, iterations=1000, l2_leaf_reg=3.0),
        dict(depth=5, learning_rate=0.02, iterations=2500, l2_leaf_reg=8.0),
        dict(depth=6, learning_rate=0.03, iterations=2000, l2_leaf_reg=10.0),
        dict(depth=4, learning_rate=0.05, iterations=1200, l2_leaf_reg=1.0),
        dict(depth=8, learning_rate=0.02, iterations=2500, l2_leaf_reg=10.0)]
OD_WAIT = 60

def _pick_diverse(res, k):
    by_depth = {}
    for r in res:
        d = r["cfg"]["depth"]
        if d not in by_depth:
            by_depth[d] = r
    return sorted(by_depth.values(), key=lambda r: -r["pr"])[:max(1, k)]

def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return {"roc_auc": round(roc_auc_score(y, p), 4),
            "pr_auc": round(average_precision_score(y, p), 4),
            "accuracy": round(accuracy_score(y, yh), 4),
            "precision": round(precision_score(y, yh, zero_division=0), 4),
            "recall": round(recall_score(y, yh, zero_division=0), 4),
            "f1": round(f1_score(y, yh, zero_division=0), 4),
            "f2": round(fbeta_score(y, yh, beta=2, zero_division=0), 4),
            "brier": round(brier_score_loss(y, p), 4)}


def op_block(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    f2 = 5 * prec * rec / np.maximum(4 * prec + rec, 1e-9)
    i1, i2 = int(np.argmax(f1)), int(np.argmax(f2))
    order = np.argsort(-p)
    ys = np.asarray(y)[order]
    out = {"thr_f1": round(float(thr[i1]), 4), "f1_at_thr": round(float(f1[i1]), 4),
           "thr_f2": round(float(thr[i2]), 4), "f2_at_thr": round(float(f2[i2]), 4),
           "precision_at_thr": round(float(prec[i2]), 4), "recall_at_thr": round(float(rec[i2]), 4)}
    for b in (0.05, 0.1, 0.2, 0.3, 0.5):
        k = max(1, int(len(p) * b))
        out[f"recall_top{int(b * 100)}"] = round(float(ys[:k].sum() / max(1, ys.sum())), 4)
    ok = prec >= 0.55
    if ok.any():
        j = int(np.argmax(np.where(ok, rec, -1)))
        out["recall_at_prec55"] = round(float(rec[j]), 4)
        out["thr_at_prec55"] = round(float(thr[j]), 4)
    for target in (0.8, 0.9, 0.95):
        m = rec >= target
        if m.any():
            jj = int(np.argmax(np.where(m, thr, -1)))
            t = float(thr[jj])
            out[f"thr_recall{int(target * 100)}"] = round(t, 4)
            out[f"alert_rate_recall{int(target * 100)}"] = round(float(np.mean(p >= t)), 4)
    return out


def _search(Xtr, ytr, Xva, yva):
    res = []
    for cfg in GRID:
        params = {**COMMON, **cfg}
        cat = CatBoostClassifier(**params, eval_metric="PRAUC", od_type="Iter",
                                 od_wait=OD_WAIT, use_best_model=True)
        cat.fit(Xtr, ytr, eval_set=(Xva, yva), verbose=False)
        pr = float(average_precision_score(yva, cat.predict_proba(Xva)[:, 1]))
        bi = int(getattr(cat, "best_iteration_", cfg["iterations"] - 1)) + 1
        res.append({"pr": pr, "cfg": cfg, "cat": cat, "best_iter": bi})
    res.sort(key=lambda r: -r["pr"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit-full", action="store_true")
    ap.add_argument("--topk", type=int, default=3)
    a = ap.parse_args()
    report = {"trained_at": dt.datetime.now().isoformat(timespec="seconds"),
              "features": FEATURES,
              "thresholds": {"low": RISK_LOW, "high": RISK_HIGH},
              "model_kind": "cat",
              "estimator": "CatBoostClassifier ensemble (Blend)" if not a.refit_full else "CatBoostClassifier",
              "protocol": "B: cv3-isotonic(train+val)" if a.refit_full else "A: blend + isotonic(val)",
              "policy": "f1",
              "horizons": {}}
    for h, hours in [(1, 24), (2, 48), (3, 72)]:
        df = pd.read_parquet(ARTIFACTS / f"dataset_{h}d.parquet")
        ty = int(df.year.max())
        vy = ty - 1
        tr = df[df.year < vy]
        va = df[df.year == vy]
        te = df[df.year == ty]
        split = f"train<{vy}, val={vy}, test={ty}"
        if len(tr) < 100 or len(va) < 50 or te.fire.nunique() < 2:
            idx = np.random.default_rng(42).permutation(len(df))
            n = int(0.8 * len(df))
            tr, te = df.iloc[idx[:n]], df.iloc[idx[n:]]
            va = tr.sample(frac=0.2, random_state=1)
            tr = tr.drop(va.index)
            split = "random80/20 + calib holdout"
        Xtr, ytr = tr[FEATURES].values, tr.fire.values
        Xva, yva = va[FEATURES].values, va.fire.values
        Xte, yte = te[FEATURES].values, te.fire.values
        Xall = np.vstack([Xtr, Xva])
        yall = np.concatenate([ytr, yva])
        res = _search(Xtr, ytr, Xva, yva)
        top = _pick_diverse(res, a.topk)
        if a.refit_full:
            b = top[0]
            params_final = {**COMMON, **b["cfg"], "iterations": b["best_iter"]}
            cal = CalibratedClassifierCV(CatBoostClassifier(**params_final), method="isotonic", cv=3)
            cal.fit(Xall, yall)
            members = [{"cfg": b["cfg"], "val_pr": round(b["pr"], 4)}]
        else:
            blend = Blend([r["cat"] for r in top])
            if FrozenEstimator is not None:
                cal = CalibratedClassifierCV(FrozenEstimator(blend), method="isotonic")
            else:
                cal = CalibratedClassifierCV(blend, method="isotonic", cv="prefit")
            cal.fit(Xva, yva)
            members = [{"cfg": r["cfg"], "val_pr": round(r["pr"], 4)} for r in top]
        pv = cal.predict_proba(Xva)[:, 1]
        thr = op_block(yva, pv)["thr_f1"]
        p = cal.predict_proba(Xte)[:, 1]
        op = op_block(yte, p)
        report["horizons"][str(hours)] = {
            "n_train": len(tr), "n_val": len(va), "n_test": len(te), "split": split,
            "best_params": {**COMMON, **top[0]["cfg"]},
            "best_iteration": top[0]["best_iter"],
            "val_pr_auc": round(top[0]["pr"], 4),
            "ensemble": members,
            "cat": metrics(yte, p),
            "decision_threshold": thr,
            "cat_at_thr": metrics(yte, p, thr),
            "op": op}
        joblib.dump(cal, ARTIFACTS / f"model_{hours}_cat.joblib")
        g = report["horizons"][str(hours)]["cat_at_thr"]
        print(f"{hours} ч: topValPR={[m['val_pr'] for m in members]} iter={top[0]['best_iter']} "
              f"ROC={g['roc_auc']} PR={g['pr_auc']} thr={thr} "
              f"precision={g['precision']} recall={g['recall']} f1={g['f1']} f2={g['f2']}", flush=True)
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    print("Сохранено:", ARTIFACTS / "metrics.json")


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"Время: {time.time() - t:.0f} с")