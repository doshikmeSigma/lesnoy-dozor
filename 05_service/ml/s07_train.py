import datetime as dt
import json
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             precision_score, recall_score, f1_score, brier_score_loss)
from core.config import ARTIFACTS, FEATURES, RISK_LOW, RISK_HIGH

def metrics(y, p):
    yh = (p >= 0.5).astype(int)
    return {"roc_auc": round(roc_auc_score(y, p), 4),
            "pr_auc": round(average_precision_score(y, p), 4),
            "accuracy": round(accuracy_score(y, yh), 4),
            "precision": round(precision_score(y, yh, zero_division=0), 4),
            "recall": round(recall_score(y, yh, zero_division=0), 4),
            "f1": round(f1_score(y, yh, zero_division=0), 4),
            "brier": round(brier_score_loss(y, p), 4)}

def main():
    report = {"trained_at": dt.datetime.now().isoformat(timespec="seconds"),
              "features": FEATURES, "thresholds": {"low": RISK_LOW, "high": RISK_HIGH},
              "horizons": {}}
    for h, hours in [(1, 24), (2, 48), (3, 72)]:
        df = pd.read_parquet(ARTIFACTS / f"dataset_{h}d.parquet")
        test_year = int(df.year.max())
        tr, te = df[df.year < test_year], df[df.year == test_year]
        if len(tr) < 100 or te.fire.nunique() < 2:
            tr = df.sample(frac=0.8, random_state=42); te = df.drop(tr.index)
            test_year = "random80/20"
        Xtr, ytr = tr[FEATURES].values, tr.fire.values
        Xte, yte = te[FEATURES].values, te.fire.values
        models = {
            "gb": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                                 max_leaf_nodes=31, l2_regularization=1.0,
                                                 random_state=42),
            "lr": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(max_iter=2000)),
        }
        report["horizons"][str(hours)] = {"n_train": len(tr), "n_test": len(te), "split": str(test_year)}
        for kind, model in models.items():
            model.fit(Xtr, ytr)
            p = model.predict_proba(Xte)[:, 1]
            m = metrics(yte, p)
            report["horizons"][str(hours)][kind] = m
            joblib.dump(model, ARTIFACTS / f"model_{hours}_{kind}.joblib")
            print(f"{hours} ч [{kind}]: ROC-AUC={m['roc_auc']} PR-AUC={m['pr_auc']} F1={m['f1']}")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("Модели и metrics.json сохранены в", ARTIFACTS)

if __name__ == "__main__":
    import time
    _t = time.time()
    main()
    print(f"Время: {time.time() - _t:.0f} с")