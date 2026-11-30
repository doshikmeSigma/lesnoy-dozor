import datetime as dt
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             precision_score, recall_score, f1_score, brier_score_loss)
from core.config import ARTIFACTS, FEATURES, RISK_LOW, RISK_HIGH

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None


def metrics(y, p):
    yh = (p >= 0.5).astype(int)
    return {"roc_auc": round(roc_auc_score(y, p), 4),
            "pr_auc": round(average_precision_score(y, p), 4),
            "accuracy": round(accuracy_score(y, yh), 4),
            "precision": round(precision_score(y, yh, zero_division=0), 4),
            "recall": round(recall_score(y, yh, zero_division=0), 4),
            "f1": round(f1_score(y, yh, zero_division=0), 4),
            "brier": round(brier_score_loss(y, p), 4)}


GRID = [
    dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0),
    dict(max_iter=500, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0),
    dict(max_iter=500, learning_rate=0.04, max_leaf_nodes=63, min_samples_leaf=60, l2_regularization=2.0),
    dict(max_iter=700, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=2.0),
    dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0),
    dict(max_iter=600, learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=80, l2_regularization=3.0),
]


def main():
    report = {"trained_at": dt.datetime.now().isoformat(timespec="seconds"),
              "features": FEATURES, "thresholds": {"low": RISK_LOW, "high": RISK_HIGH},
              "horizons": {}}
    for h, hours in [(1, 24), (2, 48), (3, 72)]:
        df = pd.read_parquet(ARTIFACTS / f"dataset_{h}d.parquet")
        test_year = int(df.year.max())
        val_year = test_year - 1
        tr = df[df.year < val_year]
        va = df[df.year == val_year]
        te = df[df.year == test_year]
        split = f"train<{val_year}, val={val_year}, test={test_year}"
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

        best, best_ap = None, -1.0
        for cfg in GRID:
            m = HistGradientBoostingClassifier(random_state=42, early_stopping=False, **cfg)
            m.fit(Xtr, ytr)
            ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
            if ap > best_ap:
                best_ap, best = ap, cfg
        gb = HistGradientBoostingClassifier(random_state=42, early_stopping=False, **best)
        gb.fit(Xtr, ytr)
        if FrozenEstimator is not None:
            cal = CalibratedClassifierCV(FrozenEstimator(gb), method="isotonic")
        else:
            cal = CalibratedClassifierCV(gb, method="isotonic", cv="prefit")
        cal.fit(Xva, yva)
        p_gb = cal.predict_proba(Xte)[:, 1]

        lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(max_iter=2000))
        lr.fit(Xtr, ytr)
        p_lr = lr.predict_proba(Xte)[:, 1]

        report["horizons"][str(hours)] = {
            "n_train": len(tr), "n_val": len(va), "n_test": len(te), "split": split,
            "best_params": best, "gb": metrics(yte, p_gb), "lr": metrics(yte, p_lr)}
        joblib.dump(cal, ARTIFACTS / f"model_{hours}_gb.joblib")
        joblib.dump(lr, ARTIFACTS / f"model_{hours}_lr.joblib")
        g = report["horizons"][str(hours)]["gb"]
        print(f"{hours} ч [gb]: ROC-AUC={g['roc_auc']} PR-AUC={g['pr_auc']} "
              f"F1={g['f1']} Brier={g['brier']} | params={best}")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("Модели и metrics.json сохранены в", ARTIFACTS)


if __name__ == "__main__":
    _t = time.time()
    main()
    print(f"Время: {time.time() - _t:.0f} с")