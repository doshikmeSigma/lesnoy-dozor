import argparse
import json
import subprocess
import sys
import time
import numpy as np
from core.config import CLIMATE, GEO, LAYERS, RASTERS, FIRES, ARTIFACTS, ROOT
from ml import s01_boundaries, s02_osm, s03_relief, s04_fires, s05_climate, s10_landcover, s10b_lc_radius

LAYER_NAMES = ["settlements", "roads", "rail", "power", "water", "airports", "forest"]
LC_VARS = ("forest", "grass", "wetland")
LC_RADIUS_VARS = tuple(f"{v}_{r}km" for v in LC_VARS for r in (3, 5))


def _count(p):
    try:
        return len(json.loads(p.read_text(encoding="utf-8"))["features"])
    except Exception:
        return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--full-climate", action="store_true")
    ap.add_argument("--skip-climate", action="store_true")
    ap.add_argument("--no-forest", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    steps = []
    t0 = time.time()

    def run(name, fn):
        t = time.time()
        print(f"\n=== {name} ===", flush=True)
        fn()
        steps.append((name, time.time() - t))

    run("s01 границы области и районов", lambda: s01_boundaries.main(a.force))
    run("s02 слои OSM (лес включён)", lambda: s02_osm.main(not a.no_forest, a.force, None, a.workers))
    run("s03 рельеф SRTM", lambda: s03_relief.main(a.force))
    run("s04 пожары 1-ЛО", lambda: s04_fires.main())
    if a.skip_climate:
        print("\n=== s05 климат пропущен по флагу ===")
    elif a.full_climate or not (CLIMATE / "cube.npz").exists():
        run("s05 климат-куб полностью", lambda: s05_climate.main(False, False))
    else:
        run("s05 климат-куб обновление", lambda: s05_climate.main(True, False))
    if a.force or not all((RASTERS / "landcover" / f"{v}.tif").exists() for v in LC_VARS):
        run("s10 топливо WorldCover", s10_landcover.main)
    else:
        print("\n=== s10 топливо WorldCover уже готово, пропуск ===")
    lc_done = any(n.startswith("s10 ") for n, _ in steps)
    if lc_done or not all((RASTERS / "landcover" / f"{v}.tif").exists() for v in LC_RADIUS_VARS):
        run("s10b топливо в радиусах 3 и 5 км", s10b_lc_radius.main)
    else:
        print("\n=== s10b радиусы 3/5 км уже готовы, пропуск ===")
    if a.train:
        from ml import s06_dataset
        run("s06 датасеты 24/48/72", s06_dataset.main)
        run("s07 обучение и калибровка",
            lambda: subprocess.run([sys.executable, "-m", "ml.s07_train"],
                                   cwd=str(ROOT), check=True))

    print("\n=== Итог ===")
    for name, sec in steps:
        print(f"  {name}: {sec / 60:.1f} мин")
    print(f"  всего: {(time.time() - t0) / 60:.1f} мин")

    checks = [
        ("границы региона", GEO / "region.geojson"),
        ("границы районов", GEO / "districts.geojson"),
        ("рельеф", RASTERS / "relief" / "meta.json"),
        ("пожары", FIRES / "points.geojson"),
        ("климат-куб", CLIMATE / "cube.npz"),
    ]
    checks += [(f"слой {n}", LAYERS / n / "all.geojson") for n in LAYER_NAMES]
    checks += [(f"топливо {v}", RASTERS / "landcover" / f"{v}.tif") for v in LC_VARS + LC_RADIUS_VARS]
    if a.train:
        checks += [("метрики", ARTIFACTS / "metrics.json")]
        checks += [(f"модель {h} ч", ARTIFACTS / f"model_{h}_cat.joblib") for h in (24, 48, 72)]
    bad = []
    for name, p in checks:
        ok = p.exists()
        print(f"  [{'OK' if ok else 'НЕТ'}] {name}")
        if not ok:
            bad.append(name)

    print("\n=== Наполнение слоёв ===")
    empty = []
    for n in LAYER_NAMES:
        c = _count(LAYERS / n / "all.geojson")
        print(f"  {n}: {c} объектов")
        if c <= 0:
            empty.append(n)
    if (FIRES / "points.geojson").exists():
        print(f"  пожары: {_count(FIRES / 'points.geojson')} точек")
    if (CLIMATE / "cube.npz").exists():
        with np.load(CLIMATE / "cube.npz") as z:
            print(f"  климат-куб: {z['dates'][0]} .. {z['dates'][-1]}, ячеек {z['tmean'].shape[1]}")
    if empty:
        print(f"  ВНИМАНИЕ: пустые слои {empty} — признаки по ним будут пустыми. "
              f"Перезапусти: python -m ml.s02_osm --force --only {','.join(empty)}")
    if bad:
        raise SystemExit(f"Не готово: {', '.join(bad)}. Повтори запуск, готовые шаги будут пропущены.")
    print("\nВсё готово. Запуск сервиса: uvicorn backend.app.main:app --port 8000")


if __name__ == "__main__":
    main()