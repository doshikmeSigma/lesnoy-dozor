import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

os.environ["PYTHONUTF8"] = "1"

ROOT = Path(__file__).resolve().parent
SVC = ROOT / "service"
VENV = SVC / ".venv"
REQ = SVC / "requirements.txt"
LOGS = SVC / "logs"

MODEL_CHECK = """
import json, joblib
from core.config import ARTIFACTS, FEATURES
nf = len(FEATURES)
mp = ARTIFACTS / "metrics.json"
meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
n_meta = len(meta.get("features") or [])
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
missing, broken, mismatch, diag = [], [], [], {}
for h in (24, 48, 72):
    p = ARTIFACTS / f"model_{h}_cat.joblib"
    if not p.exists():
        missing.append(h); continue
    try:
        m = joblib.load(p)
        n = nfeat(m)
        if not n:
            n = n_meta or None
        diag[h] = {"model": n, "meta": n_meta, "config": nf}
        if not n or int(n) != nf:
            mismatch.append(h)
    except Exception as ex:
        broken.append(h); diag[h] = {"error": str(ex)[:120]}
info = {"missing": missing, "broken": broken, "mismatch": mismatch, "diag": diag,
        "features": nf, "trained_at": meta.get("trained_at"), "roc_auc": {}}
for h, v in (meta.get("horizons") or {}).items():
    info["roc_auc"][h] = (v.get("cat") or {}).get("roc_auc")
print(json.dumps(info))
"""

def venv_python():
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

def sh(args, check=True):
    print(">", " ".join(str(a) for a in args), flush=True)
    r = subprocess.run([str(a) for a in args], cwd=str(SVC))
    if check and r.returncode != 0:
        raise SystemExit(f"Команда завершилась с кодом {r.returncode}")

def ensure_venv():
    py = venv_python()
    if not py.exists():
        print("Создаю виртуальное окружение…", flush=True)
        sh([sys.executable, "-m", "venv", VENV])
    stamp = VENV / ".req_hash"
    h = hashlib.sha256(REQ.read_bytes()).hexdigest()
    if not stamp.exists() or stamp.read_text(encoding="utf-8").strip() != h:
        print("Устанавливаю зависимости…", flush=True)
        sh([py, "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "on", "-r", REQ])
        stamp.write_text(h, encoding="utf-8")
    else:
        print("Зависимости уже установлены.", flush=True)
    return py

def free_port(preferred):
    for p in range(preferred, preferred + 40):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise SystemExit(f"Нет свободного порта рядом с {preferred}")

def prepare_data(py, offline):
    if not (SVC / "data" / "geo" / "region.geojson").exists():
        print("Данных нет — скачиваю готовый архив из релиза GitHub…", flush=True)
        r = subprocess.run([str(py), "-m", "ml.s00_bootstrap"], cwd=str(SVC))
        if r.returncode != 0:
            print("Релиз недоступен — буду качать данные с источников (это долго).", flush=True)
    args = [py, "-m", "ml.run_all"]
    if offline:
        args.append("--skip-climate")
    sh(args)

def inspect_models(py):
    r = subprocess.run([str(py), "-c", MODEL_CHECK], cwd=str(SVC),
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        return {"error": (r.stderr or "").strip()[-400:]}
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error": (r.stdout or "").strip()[-400:]}

def problems(info):
    if "error" in info:
        return [f"проверка моделей не удалась: {info['error']}"]
    out = []
    if info.get("missing"):
        out.append(f"нет моделей для горизонтов {info['missing']}")
    if info.get("broken"):
        out.append(f"модели не читаются (версия sklearn?) для {info['broken']}")
    if info.get("mismatch"):
        d = info.get("diag") or {}
        detail = "; ".join(f"{h}: модель={d.get(h, {}).get('model')}, config={info.get('features')}"
                           for h in info["mismatch"])
        out.append(f"число признаков не совпадает с FEATURES ({detail})")
    return out

def train_models(py):
    print("\nОбучаю модели: датасеты, затем обучение и калибровка (~5–7 мин)…", flush=True)
    sh([py, "-m", "ml.s06_dataset"])
    sh([py, "-m", "ml.s07_train"])

def ensure_models(py, force, forbid, skip=False):
    if skip:
        print("Проверка моделей пропущена (--skip-check) — запускаю сервис как есть.", flush=True)
        return
    info = inspect_models(py)
    bad = problems(info)
    if force:
        print("Флаг --train: переобучаю модели принудительно.", flush=True)
        train_models(py)
        info = inspect_models(py)
        bad = problems(info)
    elif bad:
        reason = "; ".join(bad)
        if forbid:
            raise SystemExit(f"Модели не готовы ({reason}). Флаг --no-train запрещает обучение. "
                             f"Запусти: python start.py --train")
        print(f"Модели не готовы ({reason}) — обучаю сам.", flush=True)
        train_models(py)
        info = inspect_models(py)
        bad = problems(info)
    if bad:
        raise SystemExit(f"Модели так и не готовы: {'; '.join(bad)}")
    print(f"Модели готовы: обучено {info.get('trained_at')}, признаков {info.get('features')}, "
          f"ROC-AUC по горизонтам {info.get('roc_auc')}", flush=True)

def launch(py, port, micro):
    LOGS.mkdir(exist_ok=True)
    procs = []
    urls = {}
    if micro:
        for h, pref in ((24, 8001), (48, 8002), (72, 8003)):
            p = free_port(pref)
            log = open(LOGS / f"forecast_{h}.log", "w", encoding="utf-8")
            pr = subprocess.Popen(
                [str(py), "-m", "uvicorn", "forecast_service.app:app", "--port", str(p)],
                cwd=str(SVC), env=dict(os.environ, HORIZON=str(h)),
                stdout=log, stderr=subprocess.STDOUT)
            procs.append(pr)
            urls[h] = f"http://127.0.0.1:{p}"
            print(f"Микросервис {h} ч → порт {p}", flush=True)
    env = dict(os.environ)
    for h, u in urls.items():
        env[f"LD_FORECAST_{h}"] = u
    bp = free_port(port)
    pr = subprocess.Popen(
        [str(py), "-m", "uvicorn", "backend.app.main:app", "--port", str(bp)],
        cwd=str(SVC), env=env)
    procs.append(pr)
    return procs, bp

def wait_health(port, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False

def stop(procs):
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-micro", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--skip-check", action="store_true")
    a = ap.parse_args()
    if not REQ.exists():
        raise SystemExit(f"Не найден {REQ}. Запусти скрипт из корня репозитория.")
    if a.train and a.no_train:
        raise SystemExit("Флаги --train и --no-train взаимоисключающие.")
    py = ensure_venv()
    prepare_data(py, a.offline)
    ensure_models(py, a.train, a.no_train, a.skip_check)
    procs, bp = launch(py, a.port, not a.no_micro)
    try:
        if not wait_health(bp):
            print(f"Backend не поднялся. Логи микросервисов: {LOGS}")
            stop(procs)
            raise SystemExit(1)
        url = f"http://127.0.0.1:{bp}"
        print(f"\nСервис готов: {url}")
        print(f"Swagger: {url}/docs")
        print(f"Логи микросервисов: {LOGS}")
        print("Перед первым расчётом карты риска нажмите «Загрузить данные» в блоке «Прогноз».")
        print("Остановка: Ctrl+C\n")
        if not a.no_browser:
            webbrowser.open(url)
        while procs[-1].poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nОстанавливаю процессы…")
    finally:
        stop(procs)

if __name__ == "__main__":
    main()