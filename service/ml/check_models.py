import json
import joblib
from core.config import ARTIFACTS, FEATURES

def nfeat(m):
    for obj in (m, getattr(m, "estimator", None)):
        n = getattr(obj, "n_features_in_", None)
        if n:
            return int(n)
    for c in getattr(m, "calibrated_classifiers_", []):
        e = getattr(c, "estimator", None)
        e = getattr(e, "estimator", e)
        for cat in getattr(e, "models", []) or []:
            n = getattr(cat, "n_features_in_", None)
            if n:
                return int(n)
            fn = getattr(cat, "feature_names_", None)
            if fn:
                return len(fn)
    return None

def main():
    mp = ARTIFACTS / "metrics.json"
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    print("config FEATURES =", len(FEATURES))
    print("metrics features =", len(meta.get("features") or []), "| trained_at =", meta.get("trained_at"))
    for h in (24, 48, 72):
        p = ARTIFACTS / f"model_{h}_cat.joblib"
        if not p.exists():
            print(h, "НЕТ ФАЙЛА")
            continue
        m = joblib.load(p)
        print(h, "модель признаков =", nfeat(m), "| тип =", type(m).__name__)

if __name__ == "__main__":
    main()