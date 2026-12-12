import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score
from core.config import ARTIFACTS, FEATURES
from ml.model_utils import make_gb
from ml.s08_experiments import block_groups, threshold_metrics

PINNED = dict(max_iter=400, learning_rate=0.01, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0)

def main():
    df = pd.read_parquet(ARTIFACTS / "dataset_1d.parquet")
    ty = int(df.year.max())
    work = df[df.year < ty].reset_index(drop=True)
    te = df[df.year == ty]
    X, y, g = work[FEATURES].values, work.fire.values, block_groups(work)
    Xte, yte = te[FEATURES].values, te.fire.values
    rf = make_pipeline(SimpleImputer(strategy="median"),
                       RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                              min_samples_leaf=3, n_jobs=-1, random_state=42))
    sets = {
        "gb_single": [make_gb(dict(random_state=42, early_stopping=False, **PINNED))],
        "gb_bag5": [make_gb(dict(random_state=s, early_stopping=False, **PINNED)) for s in (42, 7, 2024, 1, 123)],
        "ens_gb_rf": [make_gb(dict(random_state=42, early_stopping=False, **PINNED)), rf],
    }
    for name, models in sets.items():
        oof = np.zeros(len(y))
        for tr, va in GroupKFold(5).split(X, y, g):
            ps = []
            for m in models:
                mm = clone(m)
                mm.fit(X[tr], y[tr])
                ps.append(mm.predict_proba(X[va])[:, 1])
            oof[va] = np.mean(ps, axis=0)
        tm = threshold_metrics(y, oof)
        ps = []
        for m in models:
            mm = clone(m)
            mm.fit(X, y)
            ps.append(mm.predict_proba(Xte)[:, 1])
        pt = np.mean(ps, axis=0)
        tt = threshold_metrics(yte, pt)
        print(f"{name}: CV ROC={roc_auc_score(y, oof):.4f} PR={average_precision_score(y, oof):.4f} "
              f"r@10={tm['recall_top10']} r@30={tm['recall_top30']} | "
              f"TEST ROC={roc_auc_score(yte, pt):.4f} PR={average_precision_score(yte, pt):.4f} "
              f"r@30={tt['recall_top30']} r@prec55={tt['recall_at_prec_floor']}", flush=True)


if __name__ == "__main__":
    main()