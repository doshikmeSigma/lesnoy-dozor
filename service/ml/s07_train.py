import argparse
import datetime as dt
import json
import time
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             precision_score, recall_score, f1_score, fbeta_score,
                             brier_score_loss, precision_recall_curve)
from core.config import ARTIFACTS, FEATURES, RISK_LOW, RISK_HIGH
from ml.blend import Blend
from ml.s08_experiments import block_groups

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None

COMMON = dict(loss_function="Logloss", bootstrap_type="Bernoulli", subsample=0.8,
              rsm=0.9, thread_count=4, random_seed=42, verbose=0,
              allow_writing_files=False)
GRID = [dict(depth=4, learning_rate=0.03, iterations=1500, l2_leaf_reg=3.0),
        dict(depth=5, learning_rate=0.03, iterations=1500, l2_leaf_reg=3.0),
        dict(depth=6, learning_rate=0.03, iterations=2000, l2_leaf_reg=5.0),
        dict(depth=8, learning_rate=0.02, iterations=2500, l2_leaf_reg=10.0)]
OD_WAIT = 60
RECALL_MIN = 0.7

def _pick_diverse(res, k, key="pr"):
    res = sorted(res, key=lambda r: -r[key])
    picked, depths = [], set()
    for r in res:
        if r["cfg"]["depth"] not in depths:
            picked.append(r)
            depths.add(r["cfg"]["depth"])
        if len(picked) >= k:
            break
    if len(picked) < k:
        for r in res:
            if r not in picked:
                picked.append(r)
            if len(picked) >= k:
                break
    return picked[:max(1, k)]

def f1_at_recall(y, p, rmin=RECALL_MIN):
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    ok = rec >= rmin
    j = int(np.argmax(np.where(ok, f1, -1))) if ok.any() else int(np.argmax(f1))
    return float(f1[j]), float(thr[j])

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

def _search(Xtr, ytr, Xva, yva):
    res = []
    for i, cfg in enumerate(GRID):
        seed = 42 + i
        params = {**COMMON, **cfg, "random_seed": seed}
        cat = CatBoostClassifier(**params, eval_metric="PRAUC", od_type="Iter",
                                 od_wait=OD_WAIT, use_best_model=True)
        cat.fit(Xtr, ytr, eval_set=(Xva, yva), verbose=False)
        pv = cat.predict_proba(Xva)[:, 1]
        pr = float(average_precision_score(yva, pv))
        score, thr = f1_at_recall(yva, pv)
        bi = int(getattr(cat, "best_iteration_", cfg["iterations"] - 1)) + 1
        res.append({"pr": pr, "score": score, "thr": thr, "seed": seed,
                    "cfg": cfg, "cat": cat, "best_iter": bi})
    res.sort(key=lambda r: -r["pr"])
    return res

def _cv_pr(Xw, yw, gw, cfg, seed, iters, folds):
    oof = np.zeros(len(yw), np.float64)
    for tr, va in GroupKFold(n_splits=folds).split(Xw, yw, gw):
        m = CatBoostClassifier(**{**COMMON, **cfg, "random_seed": seed, "iterations": iters})
        m.fit(Xw[tr], yw[tr], verbose=False)
        oof[va] = m.predict_proba(Xw[va])[:, 1]
    return float(average_precision_score(yw, oof))

def _member(r):
    out = {"cfg": r["cfg"], "seed": r["seed"], "val_pr": round(r["pr"], 4),
           "val_f1_at_recall": round(r["score"], 4)}
    if "cv_pr" in r:
        out["cv_pr"] = round(r["cv_pr"], 4)
    return out

def _q(p, y):
    pos = p[y == 1]
    neg = p[y == 0]
    def five(v):
        if len(v) == 0:
            return [0, 0, 0, 0, 0]
        return [round(float(x), 4) for x in np.quantile(v, [0, 0.25, 0.5, 0.75, 1])]
    return {"pos": five(pos), "neg": five(neg)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit-full", action="store_true")
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--precision", type=float, default=0.0)
    ap.add_argument("--cv-folds", dest="cv_folds", type=int, default=3)
    ap.add_argument("--cv-top", dest="cv_top", type=int, default=6)
    ap.add_argument("--no-cv", dest="no_cv", action="store_true")
    a = ap.parse_args()
    report = {"trained_at": dt.datetime.now().isoformat(timespec="seconds"),
              "features": FEATURES,
              "thresholds": {"low": RISK_LOW, "high": RISK_HIGH},
              "model_kind": "cat",
              "estimator": "CatBoostClassifier ensemble (Blend)" if not a.refit_full else "CatBoostClassifier",
              "protocol": "B: cv3-isotonic(train+val)" if a.refit_full else "A: blend + isotonic(val)",
              "policy": f"prec>={a.precision}" if a.precision > 0 else "f1",
              "horizons": {}, "boxplot": {}}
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
        pool, sel_key = res, "pr"
        cv_note = "val-year PR-AUC"
        if not a.no_cv:
            work = df[df.year < ty]
            gw = block_groups(work)
            ng = len(set(gw))
            if ng >= a.cv_folds and len(work) > 200:
                Xw, yw = work[FEATURES].values, work.fire.values
                pool = sorted(res, key=lambda r: -r["pr"])[:max(a.topk, a.cv_top)]
                print(f"  {hours} ч: spatial CV {a.cv_folds} фолдов, блоков {ng}, конфигов {len(pool)}", flush=True)
                for r in pool:
                    r["cv_pr"] = _cv_pr(Xw, yw, gw, r["cfg"], r["seed"], r["best_iter"], a.cv_folds)
                    print(f"    depth={r['cfg']['depth']} lr={r['cfg']['learning_rate']} "
                          f"valPR={r['pr']:.4f} cvPR={r['cv_pr']:.4f}", flush=True)
                sel_key = "cv_pr"
                cv_note = f"GroupKFold{a.cv_folds} spatial100km OOF PR-AUC (train+val)"
            else:
                print(f"  {hours} ч: CV пропуск (блоков {ng} < {a.cv_folds})", flush=True)
        top = _pick_diverse(pool, a.topk, sel_key)
        if a.refit_full:
            b = top[0]
            params_final = {**COMMON, **b["cfg"], "random_seed": b["seed"], "iterations": b["best_iter"]}
            cal = CalibratedClassifierCV(CatBoostClassifier(**params_final), method="isotonic", cv=3)
            cal.fit(Xall, yall)
            members = [_member(b)]
        else:
            blend = Blend([r["cat"] for r in top])
            if FrozenEstimator is not None:
                cal = CalibratedClassifierCV(FrozenEstimator(blend), method="isotonic")
            else:
                cal = CalibratedClassifierCV(blend, method="isotonic", cv="prefit")
            cal.fit(Xva, yva)
            members = [_member(r) for r in top]
        pv = cal.predict_proba(Xva)[:, 1]
        ptr = cal.predict_proba(Xtr)[:, 1]
        p = cal.predict_proba(Xte)[:, 1]
        thr = round(thr_at_precision(yva, pv, a.precision), 4) if a.precision > 0 else round(robust_thr(yva, pv), 4)
        op = op_block(yte, p)
        report["horizons"][str(hours)] = {
            "n_train": len(tr), "n_val": len(va), "n_test": len(te), "split": split,
            "selection": cv_note,
            "best_params": {**COMMON, **top[0]["cfg"], "random_seed": top[0]["seed"]},
            "best_iteration": top[0]["best_iter"],
            "val_pr_auc": round(top[0]["pr"], 4),
            "ensemble": members,
            "cat": metrics(yte, p),
            "decision_threshold": thr,
            "cat_at_thr": metrics(yte, p, thr),
            "train_at_thr": {**metrics(ytr, ptr, thr), "n": len(tr)},
            "val_at_thr": {**metrics(yva, pv, thr), "n": len(va)},
            "op": op}
        report["boxplot"][str(hours)] = {
            "train": _q(ptr, ytr), "val": _q(pv, yva), "test": _q(p, yte)}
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