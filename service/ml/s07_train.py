import argparse
import datetime as dt
import json
import time
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             precision_score, recall_score, f1_score, fbeta_score,
                             brier_score_loss, precision_recall_curve)
from core.config import ARTIFACTS, FEATURES, RISK_LOW, RISK_HIGH
from ml.blend import Blend, Calibrated
from ml.s08_experiments import block_groups

COMMON = dict(loss_function="Logloss", bootstrap_type="Bernoulli", subsample=0.8,
              rsm=0.9, thread_count=4, random_seed=42, verbose=0,
              allow_writing_files=False)
GRID = [dict(depth=4, learning_rate=0.03, iterations=1500, l2_leaf_reg=3.0),
        dict(depth=5, learning_rate=0.03, iterations=1500, l2_leaf_reg=3.0),
        dict(depth=6, learning_rate=0.03, iterations=2000, l2_leaf_reg=5.0),
        dict(depth=8, learning_rate=0.02, iterations=2500, l2_leaf_reg=10.0)]
OD_WAIT = 60
RECALL_MIN = 0.7

def thr_at_precision(y, p, pmin):
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    ok = prec >= pmin
    if not ok.any():
        return float(thr[int(np.argmax(prec))])
    j = int(np.argmax(np.where(ok, rec, -1)))
    return float(thr[j])

def robust_thr(y, p, n_boot=200, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    thrs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        pb = p[idx]
        prec, rec, thr = precision_recall_curve(yb, pb)
        prec, rec = prec[:-1], rec[:-1]
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        thrs.append(float(thr[int(np.argmax(f1))]))
    return float(np.median(thrs)) if thrs else op_block(y, p)["thr_f1"]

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

def _q(p, y):
    pos = p[y == 1]
    neg = p[y == 0]
    def five(v):
        if len(v) == 0:
            return [0, 0, 0, 0, 0]
        return [round(float(x), 4) for x in np.quantile(v, [0, 0.25, 0.5, 0.75, 1])]
    return {"pos": five(pos), "neg": five(neg)}

def cv_oof(X, y, groups, cfg, seed, folds):
    """Out-of-fold прогнозы внутри train: отдельная отложенная выборка не нужна."""
    oof, iters = np.zeros(len(y)), []
    for tr, ho in GroupKFold(n_splits=folds).split(X, y, groups):
        m = CatBoostClassifier(**{**COMMON, **cfg, "random_seed": seed}, eval_metric="PRAUC",
                               od_type="Iter", od_wait=OD_WAIT, use_best_model=True)
        m.fit(X[tr], y[tr], eval_set=(X[ho], y[ho]), verbose=False)
        oof[ho] = m.predict_proba(X[ho])[:, 1]
        iters.append(m.get_best_iteration() + 1)
    return oof, max(1, int(np.mean(iters)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--precision", type=float, default=0.0)
    ap.add_argument("--cv-folds", type=int, default=3)
    a = ap.parse_args()
    report = {"trained_at": dt.datetime.now().isoformat(timespec="seconds"), "features": FEATURES,
              "thresholds": {"low": RISK_LOW, "high": RISK_HIGH}, "model_kind": "cat",
              "estimator": "CatBoostClassifier ensemble (Blend)",
              "protocol": "train/test: blend + isotonic(train OOF)",
              "policy": f"prec>={a.precision}" if a.precision > 0 else "f1",
              "horizons": {}, "boxplot": {}}
    for h, hours in [(1, 24), (2, 48), (3, 72)]:
        df = pd.read_parquet(ARTIFACTS / f"dataset_{h}d.parquet")
        ty = int(df.year.max())
        tr, te = df[df.year < ty], df[df.year == ty]
        if tr.fire.nunique() < 2 or te.fire.nunique() < 2:
            raise RuntimeError("В train и test должны быть оба класса: проверьте датасет")
        Xtr, ytr = tr[FEATURES].values, tr.fire.values
        Xte, yte = te[FEATURES].values, te.fire.values
        groups = block_groups(tr)
        folds = min(a.cv_folds, len(set(groups)))
        res = []
        for i, cfg in enumerate(GRID):
            oof, iters = cv_oof(Xtr, ytr, groups, cfg, 42 + i, folds)
            res.append({"cfg": cfg, "seed": 42 + i, "oof": oof, "iters": iters,
                        "pr": float(average_precision_score(ytr, oof))})
            print(f"  {hours} ч: depth={cfg['depth']} cvPR={res[-1]['pr']:.4f}", flush=True)
        top = sorted(res, key=lambda r: -r["pr"])[:max(1, a.topk)]
        models = [CatBoostClassifier(**{**COMMON, **r["cfg"], "random_seed": r["seed"],
                                        "iterations": r["iters"]}).fit(Xtr, ytr) for r in top]
        oof = np.mean([r["oof"] for r in top], axis=0)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, ytr)
        model = Calibrated(Blend(models), iso)
        pcv = iso.predict(oof)
        thr = round(thr_at_precision(ytr, pcv, a.precision) if a.precision > 0 else robust_thr(ytr, pcv), 4)
        ptr, p = model.predict_proba(Xtr)[:, 1], model.predict_proba(Xte)[:, 1]
        report["horizons"][str(hours)] = {
            "n_train": len(tr), "n_test": len(te), "split": f"train<{ty}, test={ty}",
            "selection": f"GroupKFold{folds} spatial100km OOF PR-AUC (train)",
            "best_params": {**COMMON, **top[0]["cfg"], "random_seed": top[0]["seed"]},
            "best_iteration": top[0]["iters"], "cv_pr_auc": round(top[0]["pr"], 4),
            "ensemble": [{"cfg": r["cfg"], "seed": r["seed"], "cv_pr": round(r["pr"], 4)} for r in top],
            "cat": metrics(yte, p), "decision_threshold": thr, "cat_at_thr": metrics(yte, p, thr),
            "train_at_thr": {**metrics(ytr, ptr, thr), "n": len(tr)}, "op": op_block(yte, p)}
        report["boxplot"][str(hours)] = {"train": _q(ptr, ytr), "test": _q(p, yte)}
        joblib.dump(model, ARTIFACTS / f"model_{hours}_cat.joblib")
        print(f"{hours} ч: test {report['horizons'][str(hours)]['cat_at_thr']}", flush=True)
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Сохранено:", ARTIFACTS / "metrics.json")

if __name__ == "__main__":
    t = time.time()
    main()
    print(f"Время: {time.time() - t:.0f} с")
