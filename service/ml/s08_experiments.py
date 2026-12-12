import argparse
import json
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, brier_score_loss
from core.config import ARTIFACTS, FEATURES
from core import geo
from ml.model_utils import make_gb


def nums(s, cast=float):
    return [cast(v.strip()) for v in str(s).split(",") if v.strip()]


def block_groups(df):
    x, y = geo.TO_LOCAL.transform(df.x.values, df.y.values)
    bx = np.floor(np.asarray(x) / 100000).astype(int)
    by = np.floor(np.asarray(y) / 100000).astype(int)
    return np.array([f"{a}_{b}" for a, b in zip(bx, by)])


def make_model(kind, params):
    if kind == "gb":
        return make_gb(params)
    cls = RandomForestClassifier if kind == "rf" else ExtraTreesClassifier
    return make_pipeline(SimpleImputer(strategy="median"), cls(**params))


def key_of(kind, params, drop=()):
    return kind + "|" + json.dumps(params, sort_keys=True, default=str) + "|drop=" + ",".join(sorted(drop))


def grid(a):
    kinds = {s.strip() for s in a.kinds.split(",") if s.strip()}
    out = []
    if "gb" in kinds:
        iters = nums(a.iters, int) if a.iters else ([800] if a.quick else [400, 800, 1000, 1200, 1600])
        leaves = nums(a.leaves, int) if a.leaves else ([15, 31] if a.quick else [15, 31, 63])
        lrs = nums(a.lrs) if a.lrs else ([0.05] if a.quick else [0.02, 0.05])
        msl = nums(a.min_leaf, int) if a.min_leaf else [40]
        l2 = nums(a.l2) if a.l2 else [1.0]
        cws = [None] if a.cw == "none" else ([{0: 1.0, 1: 2.0}] if a.cw == "weighted"
                                            else [None, {0: 1.0, 1: 2.0}])
        for it in iters:
            for lv in leaves:
                for lr in lrs:
                    for ml in msl:
                        for reg in l2:
                            for cw in cws:
                                out.append(("gb", dict(max_iter=it, learning_rate=lr,
                                                       max_leaf_nodes=lv, min_samples_leaf=ml,
                                                       l2_regularization=reg, early_stopping=False,
                                                       random_state=42, class_weight=cw)))
    for kind in ("rf", "et"):
        if kind not in kinds:
            continue
        trees = nums(a.trees, int) if a.trees else ([500] if a.quick else [500, 1000])
        mfs = [float(v) if v.replace(".", "", 1).isdigit() else v
               for v in (a.max_features.split(",") if a.max_features else ["sqrt", "0.5"])]
        msl = nums(a.min_leaf, int) if a.min_leaf else [3]
        cws = [None] if a.cw == "none" else (["balanced"] if a.cw == "weighted"
                                            else [None, "balanced"])
        for n in trees:
            for mf in mfs:
                for ml in msl:
                    for cw in cws:
                        out.append((kind, dict(n_estimators=n, max_features=mf, min_samples_leaf=ml,
                                               class_weight=cw, n_jobs=-1, random_state=42)))
    return out


def threshold_metrics(y, p, budget=(0.1, 0.3), prec_floor=0.55):
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    f2 = 5 * prec * rec / np.maximum(4 * prec + rec, 1e-9)
    i1, i2 = int(np.argmax(f1)), int(np.argmax(f2))
    out = {"thr_f1": round(float(thr[i1]), 4), "f1_best": round(float(f1[i1]), 4),
           "recall_at_f1": round(float(rec[i1]), 4), "precision_at_f1": round(float(prec[i1]), 4),
           "thr_f2": round(float(thr[i2]), 4), "f2_best": round(float(f2[i2]), 4),
           "recall_at_f2": round(float(rec[i2]), 4), "precision_at_f2": round(float(prec[i2]), 4)}
    ok = prec >= prec_floor
    if ok.any():
        j = int(np.argmax(np.where(ok, rec, -1)))
        out["recall_at_prec_floor"] = round(float(rec[j]), 4)
        out["thr_at_prec_floor"] = round(float(thr[j]), 4)
    else:
        out["recall_at_prec_floor"] = 0.0
        out["thr_at_prec_floor"] = 0.5
    order = np.argsort(-p)
    ys = np.asarray(y)[order]
    for b in budget:
        k = max(1, int(len(p) * b))
        out[f"recall_top{int(b * 100)}"] = round(float(ys[:k].sum() / max(1, ys.sum())), 4)
    return out


def evaluate(df, kind, params, folds, cols):
    X = df[cols].values
    y = df.fire.values
    g = block_groups(df)
    oof = np.zeros(len(df), np.float64)
    aucs, aps = [], []
    if len(set(g)) >= folds:
        splits = list(GroupKFold(n_splits=folds).split(X, y, g))
        cv = f"GroupKFold{folds} по блокам 100 км"
    else:
        splits = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=42).split(X, y))
        cv = f"StratifiedKFold{folds} (мало блоков)"
    for tr, va in splits:
        m = make_model(kind, params)
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[va])[:, 1]
        oof[va] = p
        aucs.append(roc_auc_score(y[va], p))
        aps.append(average_precision_score(y[va], p))
    res = {"kind": kind, "params": dict(params), "key": key_of(kind, params, set(FEATURES) - set(cols)),
           "cv": cv, "roc_auc": round(float(np.mean(aucs)), 4), "roc_std": round(float(np.std(aucs)), 4),
           "pr_auc": round(float(np.mean(aps)), 4), "pr_std": round(float(np.std(aps)), 4),
           "brier_oof": round(float(brier_score_loss(y, oof)), 4)}
    res.update(threshold_metrics(y, oof))
    return res


def eval_test(df, kind, params, cols):
    ty = int(df.year.max())
    tr, te = df[df.year < ty], df[df.year == ty]
    if te.fire.nunique() < 2:
        return None
    m = make_model(kind, params)
    m.fit(tr[cols].values, tr.fire.values)
    p = m.predict_proba(te[cols].values)[:, 1]
    out = {"n_test": len(te), "test_year": ty,
           "roc_auc": round(float(roc_auc_score(te.fire, p)), 4),
           "pr_auc": round(float(average_precision_score(te.fire, p)), 4),
           "brier": round(float(brier_score_loss(te.fire, p)), 4)}
    out.update(threshold_metrics(te.fire.values, p))
    return out


def save(path, a, work_len, test_year, t0, results, done, total, cols):
    results = sorted(results, key=lambda r: r["pr_auc"], reverse=True)
    report = {"horizon": a.horizon, "n_rows_cv": work_len, "test_year_excluded": test_year,
              "folds": a.folds, "elapsed_sec": round(time.time() - t0),
              "configs_done": done, "configs_total": total,
              "features": cols, "dropped": sorted(set(FEATURES) - set(cols)), "results": results}
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=24, choices=[24, 48, 72])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--kinds", default="gb,rf,et")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--iters", default="")
    ap.add_argument("--leaves", default="")
    ap.add_argument("--lrs", default="")
    ap.add_argument("--min-leaf", dest="min_leaf", default="")
    ap.add_argument("--l2", default="")
    ap.add_argument("--trees", default="")
    ap.add_argument("--max-features", dest="max_features", default="")
    ap.add_argument("--cw", choices=["both", "none", "weighted"], default="both")
    ap.add_argument("--drop", default="")
    a = ap.parse_args()
    drop = {s.strip() for s in a.drop.split(",") if s.strip()}
    cols = [f for f in FEATURES if f not in drop]
    h = {24: 1, 48: 2, 72: 3}[a.horizon]
    df = pd.read_parquet(ARTIFACTS / f"dataset_{h}d.parquet")
    test_year = int(df.year.max())
    work = df[df.year < test_year].reset_index(drop=True)
    cfgs = grid(a)
    path = ARTIFACTS / f"experiments_{a.horizon}.json"
    prev = {}
    if a.resume and path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        for r in old.get("results", []):
            prev[r.get("key") or key_of(r["kind"], r["params"])] = r
        print(f"Продолжаю: в отчёте уже {len(prev)} конфигураций")
    current = {key_of(k, p, drop) for k, p in cfgs}
    results = [r for k, r in prev.items() if k not in current]
    print(f"Горизонт {a.horizon} ч: строк для CV {len(work)}, тестовый год {test_year} исключён, "
          f"признаков {len(cols)}, конфигураций {len(cfgs)}, фолдов {a.folds}")
    t0 = time.time()
    interrupted = False
    for i, (kind, params) in enumerate(cfgs, 1):
        k = key_of(kind, params, drop)
        if k in prev:
            results.append(prev[k])
            print(f"  [{i}/{len(cfgs)}] {kind} пропуск (есть в отчёте)", flush=True)
            continue
        t = time.time()
        try:
            r = evaluate(work, kind, params, a.folds, cols)
        except KeyboardInterrupt:
            print("\nПрервано: сохраняю то, что уже посчитано", flush=True)
            interrupted = True
            break
        except Exception as e:
            print(f"  [{i}/{len(cfgs)}] {kind} пропуск: {e}", flush=True)
            continue
        results.append(r)
        best = max(results, key=lambda r: r["pr_auc"])
        print(f"  [{i}/{len(cfgs)}] {kind} iter={params.get('max_iter', params.get('n_estimators'))} "
              f"ROC={r['roc_auc']} PR={r['pr_auc']} recall@10%={r['recall_top10']} "
              f"({time.time() - t:.0f} с) | лучший PR={best['pr_auc']} ({best['kind']})", flush=True)
        save(path, a, len(work), test_year, t0, results, i, len(cfgs), cols)
    report = save(path, a, len(work), test_year, t0, results, len(results), len(cfgs), cols)
    if a.eval_test and results and not interrupted:
        best = report["results"][0]
        report["best_on_test"] = {"kind": best["kind"], "params": best["params"],
                                  "metrics": eval_test(df, best["kind"], best["params"], cols)}
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nТоп-5 по PR-AUC:")
    for r in report["results"][:5]:
        print(f"  {r['kind']} ROC={r['roc_auc']} PR={r['pr_auc']} "
              f"recall@10%={r['recall_top10']} recall@30%={r['recall_top30']} "
              f"Brier={r['brier_oof']} params={r['params']}")
    print(f"\nОтчёт: {path}")
    if "best_on_test" in report:
        print("Лучшая конфигурация на тесте:", report["best_on_test"]["metrics"])
    if interrupted:
        print("Продолжить: добавь флаг --resume")


if __name__ == "__main__":
    main()