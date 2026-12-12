import argparse
import io
import json
import os
import subprocess
import time

_ap = argparse.ArgumentParser()
_ap.add_argument("--horizon", type=int, default=24, choices=[24, 48, 72])
_ap.add_argument("--folds", type=int, default=5)
_ap.add_argument("--threads", type=int, default=4)
_ap.add_argument("--iters", type=int, default=600)
_ap.add_argument("--lr", type=float, default=0.03)
_ap.add_argument("--seed", type=int, default=42)
_ap.add_argument("--kinds", default="lgbm,xgb,cat,histgb")
_ap.add_argument("--bench-rows", dest="bench_rows", type=int, default=100_000)
_ap.add_argument("--repeats", type=int, default=3)
_ap.add_argument("--no-artifact", action="store_true")
_ap.add_argument("--gpu", action="store_true")
A = _ap.parse_args()

os.environ["OMP_NUM_THREADS"] = str(A.threads)
os.environ["MKL_NUM_THREADS"] = str(A.threads)
os.environ["OPENBLAS_NUM_THREADS"] = str(A.threads)

import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from core.config import ARTIFACTS, FEATURES
from ml.s08_experiments import block_groups, threshold_metrics
from ml.model_utils import make_gb

GPU_KINDS = {"xgb", "cat"}
H = {24: 1, 48: 2, 72: 3}[A.horizon]

def build(kind):
    if kind == "lgbm":
        import lightgbm as lgb
        p = dict(objective="binary", n_estimators=A.iters, learning_rate=A.lr,
                 num_leaves=15, min_data_in_leaf=40, lambda_l2=1.0,
                 feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                 n_jobs=A.threads, random_state=A.seed, verbosity=-1)
        return lgb.LGBMClassifier(**p), p, lgb.__version__, "cpu"
    if kind == "xgb":
        import xgboost as xgb
        p = dict(n_estimators=A.iters, learning_rate=A.lr, max_depth=0, max_leaves=15,
                 grow_policy="lossguide", tree_method="hist", min_child_weight=10,
                 reg_lambda=1.0, subsample=0.8, colsample_bytree=0.9,
                 n_jobs=A.threads, random_state=A.seed, eval_metric="logloss", verbosity=0)
        dev = "cpu"
        if A.gpu:
            p["device"] = "cuda"
            dev = "cuda"
        return xgb.XGBClassifier(**p), p, xgb.__version__, dev
    if kind == "cat":
        import catboost as cb
        p = dict(iterations=A.iters, learning_rate=A.lr, depth=4, l2_leaf_reg=3.0,
                 loss_function="Logloss", bootstrap_type="Bernoulli", subsample=0.8,
                 rsm=0.9, thread_count=A.threads, random_seed=A.seed,
                 verbose=0, allow_writing_files=False)
        dev = "cpu"
        if A.gpu:
            p["task_type"] = "GPU"
            p["devices"] = "0"
            p["rsm"] = 1.0
            dev = "cuda:0"
        return cb.CatBoostClassifier(**p), p, cb.__version__, dev
    if kind == "histgb":
        p = dict(max_iter=A.iters, learning_rate=A.lr, max_leaf_nodes=15,
                 min_samples_leaf=40, l2_regularization=1.0,
                 early_stopping=False, random_state=A.seed)
        return make_gb(p), p, sklearn.__version__, "cpu"
    raise ValueError(kind)

def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    s = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.any():
            s += abs(y[m].mean() - p[m].mean()) * m.sum()
    return float(s / len(y))

def metrics_block(y, p):
    out = {"roc_auc": round(float(roc_auc_score(y, p)), 4),
           "pr_auc": round(float(average_precision_score(y, p)), 4),
           "brier": round(float(brier_score_loss(y, p)), 4),
           "ece": round(ece(y, p), 4)}
    out.update(threshold_metrics(y, p))
    return out

def bench_predict(model, Xbase, repeats):
    reps = max(1, A.bench_rows // len(Xbase))
    Xbig = np.tile(Xbase, (reps, 1))[:A.bench_rows]
    model.predict_proba(Xbig)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba(Xbig)
        ts.append(time.perf_counter() - t0)
    med = float(np.median(ts))
    return {"bench_rows": int(len(Xbig)),
            "predict_ms_median": round(med * 1000, 1),
            "predict_ms_per_100k": round(med * 1000 * 100_000 / len(Xbig), 1),
            "rows_per_sec": int(len(Xbig) / med),
            "repeats": repeats}

def size_kb(model):
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return round(buf.tell() / 1024, 1)

def main():
    t_start = time.perf_counter()
    ds = ARTIFACTS / f"dataset_{H}d.parquet"
    if not ds.exists():
        raise SystemExit(f"Нет dataset_{H}d.parquet. Сначала: python -m ml.run_all --train")
    if A.gpu:
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
            print(f"GPU: {r.stdout.strip()}", flush=True)
        except Exception:
            print("GPU: nvidia-smi недоступен", flush=True)
    df = pd.read_parquet(ds)
    ty = int(df.year.max())
    work = df[df.year < ty].reset_index(drop=True)
    te = df[df.year == ty].reset_index(drop=True)
    X = work[FEATURES].to_numpy(np.float32)
    y = work.fire.to_numpy(np.int64)
    g = block_groups(work)
    have_test = len(te) > 0 and te.fire.nunique() == 2
    Xte = te[FEATURES].to_numpy(np.float32) if len(te) else None
    yte = te.fire.to_numpy(np.int64) if len(te) else None

    if len(set(g)) >= A.folds:
        splits = list(GroupKFold(A.folds).split(X, y, g))
        cv_name = f"GroupKFold{A.folds} по блокам 100 км"
    else:
        splits = list(StratifiedKFold(A.folds, shuffle=True, random_state=A.seed).split(X, y))
        cv_name = f"StratifiedKFold{A.folds} (мало блоков)"

    print(f"{A.horizon} ч: work={len(work)}, test={len(te)} (год {ty}), признаков={len(FEATURES)}, "
          f"потоков={A.threads}, бюджет={A.iters} деревьев lr={A.lr}, GPU={A.gpu}", flush=True)

    rows = []
    for kind in [k.strip() for k in A.kinds.split(",") if k.strip()]:
        if A.gpu and kind not in GPU_KINDS:
            print(f"[skip] {kind}: GPU недоступен в pip-wheel, только CPU", flush=True)
            continue
        try:
            _, params, ver, dev = build(kind)
        except ImportError as e:
            print(f"[skip] {kind}: {e}", flush=True)
            continue
        print(f"\n=== {kind} v{ver} [{dev}] ===", flush=True)
        try:
            oof = np.zeros(len(y))
            fold_times, aucs, aps = [], [], []
            for fi, (tr, va) in enumerate(splits, 1):
                m, _, _, _ = build(kind)
                t0 = time.perf_counter()
                m.fit(X[tr], y[tr])
                dt = time.perf_counter() - t0
                fold_times.append(round(dt, 2))
                p = m.predict_proba(X[va])[:, 1]
                oof[va] = p
                aucs.append(roc_auc_score(y[va], p))
                aps.append(average_precision_score(y[va], p))
                print(f"  fold {fi}/{len(splits)}: fit {dt:.1f}s "
                      f"ROC={aucs[-1]:.4f} PR={aps[-1]:.4f}", flush=True)
            cv = metrics_block(y, oof)
            cv.update({"roc_std": round(float(np.std(aucs)), 4),
                       "pr_std": round(float(np.std(aps)), 4), "scheme": cv_name})

            m, params, ver, dev = build(kind)
            t0 = time.perf_counter()
            m.fit(X, y)
            final_fit = time.perf_counter() - t0

            row = {"kind": kind, "device": dev, "library_version": ver, "params": params, "cv": cv,
                   "timing": {"cv_fit_sec_total": round(sum(fold_times), 1),
                              "cv_fit_sec_per_fold": fold_times,
                              "final_fit_sec": round(final_fit, 2)},
                   "model_size_kb": size_kb(m)}
            if have_test:
                t0 = time.perf_counter()
                pt = m.predict_proba(Xte)[:, 1]
                row["timing"]["predict_test_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                row["test"] = metrics_block(yte, pt)
                base = Xte
            else:
                row["test"] = None
                base = X[:min(len(X), 2000)]
            row["timing"].update(bench_predict(m, base, A.repeats))
            rows.append(row)
            print(f"  CV PR={cv['pr_auc']}±{cv['pr_std']} ROC={cv['roc_auc']} | "
                  f"final fit {final_fit:.1f}s | pred {row['timing']['predict_ms_per_100k']} ms/100k",
                  flush=True)
        except Exception as e:
            print(f"[fail] {kind}: {type(e).__name__}: {e}", flush=True)
            continue

    if not A.no_artifact:
        pa = ARTIFACTS / f"model_{A.horizon}_cat.joblib"
        if pa.exists():
            try:
                m = joblib.load(pa)
                row = {"kind": "artifact_current", "device": "cpu", "library_version": sklearn.__version__,
                       "params": "боевая модель CatBoost", "cv": None,
                       "model_size_kb": round(pa.stat().st_size / 1024, 1), "timing": {}}
                if have_test:
                    t0 = time.perf_counter()
                    pt = m.predict_proba(Xte)[:, 1]
                    row["timing"]["predict_test_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    row["test"] = metrics_block(yte, pt)
                    base = Xte
                else:
                    base = X[:min(len(X), 2000)]
                row["timing"].update(bench_predict(m, base, A.repeats))
                rows.append(row)
                print(f"\n=== artifact_current === test PR={row['test']['pr_auc'] if row['test'] else '—'} | "
                      f"pred {row['timing']['predict_ms_per_100k']} ms/100k", flush=True)
            except Exception as e:
                print(f"[skip] artifact_current: {e}", flush=True)

    if not rows:
        raise SystemExit("Ни одна модель не оценена")

    sel = None
    cands = [r for r in rows if r.get("cv")]
    if cands:
        ref = next((r for r in cands if r["kind"] == "histgb"), None)
        pool = cands
        if ref:
            floor = ref["cv"]["recall_top30"] - 0.005
            pool = [r for r in cands if r["cv"]["recall_top30"] >= floor] or cands
        top = max(pool, key=lambda r: r["cv"]["pr_auc"])
        tie = [r for r in pool if r["cv"]["pr_auc"] >= top["cv"]["pr_auc"] - 0.005]
        tie.sort(key=lambda r: (r["timing"]["predict_ms_per_100k"], r["timing"]["final_fit_sec"]))
        sel = {"rule": "PR-AUC spatial CV; guardrail recall_top30 >= histgb-0.005; "
                       "dPR<0.005 — шум, tie-break: скорость прогноза, затем обучения",
               "best": tie[0]["kind"], "cv_pr_auc": tie[0]["cv"]["pr_auc"],
               "considered": [r["kind"] for r in pool], "tie_group": [r["kind"] for r in tie]}

    report = {"horizon": A.horizon, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "test_year": ty, "n_work": len(work), "n_test": len(te),
              "features": FEATURES, "threads": A.threads, "seed": A.seed,
              "budget": {"iters": A.iters, "lr": A.lr}, "cv_scheme": cv_name,
              "gpu": A.gpu,
              "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__,
                           "pandas": pd.__version__},
              "models": rows, "selection": sel,
              "elapsed_sec": round(time.perf_counter() - t_start, 1)}
    out = ARTIFACTS / (f"bench_{A.horizon}_gpu.json" if A.gpu else f"bench_{A.horizon}.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    def f(v, nd=4):
        return "—" if v is None else f"{v:.{nd}f}"

    print("\n" + "=" * 118)
    print(f"{'model':<18}{'CV PR':>9}{'CV ROC':>9}{'test PR':>9}{'test ROC':>9}"
          f"{'r@30 test':>10}{'fitCV s':>9}{'fitFin s':>9}{'ms/100k':>10}{'KB':>9}")
    for r in rows:
        cv, te_ = r.get("cv"), r.get("test")
        print(f"{r['kind']:<18}"
              f"{f(cv['pr_auc'] if cv else None):>9}{f(cv['roc_auc'] if cv else None):>9}"
              f"{f(te_['pr_auc'] if te_ else None):>9}{f(te_['roc_auc'] if te_ else None):>9}"
              f"{f(te_['recall_top30'] if te_ else None):>10}"
              f"{f(r['timing'].get('cv_fit_sec_total'), 1):>9}"
              f"{f(r['timing'].get('final_fit_sec'), 1):>9}"
              f"{f(r['timing']['predict_ms_per_100k'], 1):>10}{f(r['model_size_kb'], 0):>9}")
    if sel:
        print(f"\nПобедитель: {sel['best']} (CV PR={sel['cv_pr_auc']})")
        print(f"Правило: {sel['rule']}")
    print(f"Отчёт: {out} | всего {report['elapsed_sec']} с")

if __name__ == "__main__":
    main()