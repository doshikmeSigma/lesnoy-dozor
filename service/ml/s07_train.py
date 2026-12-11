import argparse
import datetime as dt
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             precision_score, recall_score, f1_score, brier_score_loss,
                             precision_recall_curve)
from core.config import ARTIFACTS, FEATURES, RISK_LOW, RISK_HIGH
from ml.model_utils import make_gb

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None

GRID = [
    dict(max_iter=400, learning_rate=0.01, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0),
    dict(max_iter=400, learning_rate=0.01, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=1.0),
    dict(max_iter=600, learning_rate=0.01, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0),
    dict(max_iter=400, learning_rate=0.02, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0),
    dict(max_iter=400, learning_rate=0.01, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0),
]
PINNED = GRID[0]


def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return {"roc_auc": round(roc_auc_score(y, p), 4),
            "pr_auc": round(average_precision_score(y, p), 4),
            "accuracy": round(accuracy_score(y, yh), 4),
            "precision": round(precision_score(y, yh, zero_division=0), 4),
            "recall": round(recall_score(y, yh, zero_division=0), 4),
            "f1": round(f1_score(y, yh, zero_division=0), 4),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--refit-full", action="store_true")
    a = ap.parse_args()
    report = {"trained_at": dt.datetime.now().isoformat(timespec="seconds"),
              "features": FEATURES,
              "thresholds": {"low": RISK_LOW, "high": RISK_HIGH},
              "model_kind": "gb",
              "protocol": "B: cv3-isotonic(train+val)" if a.refit_full else "A: train + isotonic(val)",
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
        if a.pin:
            best = dict(PINNED)
        else:
            best, best_ap = None, -1.0
            for cfg in GRID:
                m = make_gb(dict(random_state=42, early_stopping=False, **cfg))
                m.fit(Xtr, ytr)
                ap_ = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
                if ap_ > best_ap:
                    best_ap, best = ap_, cfg
        if a.refit_full:
            Xall = np.vstack([Xtr, Xva])
            yall = np.concatenate([ytr, yva])
            cal = CalibratedClassifierCV(make_gb(dict(random_state=42, early_stopping=False, **best)),
                                         method="isotonic", cv=3)
            cal.fit(Xall, yall)
        else:
            gb = make_gb(dict(random_state=42, early_stopping=False, **best))
            gb.fit(Xtr, ytr)
            if FrozenEstimator is not None:
                cal = CalibratedClassifierCV(FrozenEstimator(gb), method="isotonic")
            else:
                cal = CalibratedClassifierCV(gb, method="isotonic", cv="prefit")
            cal.fit(Xva, yva)
        p = cal.predict_proba(Xte)[:, 1]
        op = op_block(yte, p)
        report["horizons"][str(hours)] = {
            "n_train": len(tr), "n_val": len(va), "n_test": len(te), "split": split,
            "best_params": best, "gb": metrics(yte, p),
            "decision_threshold": op["thr_f2"],
            "gb_at_thr": metrics(yte, p, op["thr_f2"]),
            "op": op}
        joblib.dump(cal, ARTIFACTS / f"model_{hours}_gb.joblib")
        g = report["horizons"][str(hours)]["gb"]
        print(f"{hours} ч: ROC={g['roc_auc']} PR={g['pr_auc']} Brier={g['brier']} "
              f"recall@10%={op['recall_top10']} recall@30%={op['recall_top30']} "
              f"thr_f2={op['thr_f2']} | {best}")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("Сохранено:", ARTIFACTS / "metrics.json")


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"Время: {time.time() - t:.0f} с")