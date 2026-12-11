import argparse
import time
from core.config import TRAINING_DATA
from core import climate

def probe():
    from core.geo import load_region
    from shapely.geometry import shape
    b = shape(load_region()["geometry"]).bounds
    print("bounds региона:", b)
    small = (round(b[0], 2), round(b[1], 2), round(b[0] + 3, 2), round(b[1] + 3, 2))
    print("тестовый bbox:", small)
    data = climate._power_raw("T2M", small, "2024-01-01", "2024-01-10")
    print("ключи ответа:", list(data)[:10])
    feats = climate._power_features(data)
    print("ячеек:", len(feats))
    if feats:
        la, lo, props = feats[0]
        print("пример:", la, lo, list(props), list(props.get("T2M", {}))[:3])
    print("блоков для региона:", len(climate._blocks(b)))

def main(update=False, csv=False):
    t0 = time.time()
    if csv:
        cube = climate.cube_from_csv(TRAINING_DATA / "weather_irkutsk_daily.csv")
        print("Фолбэк 12 точек:", cube["dates"][0], cube["dates"][-1])
    elif update:
        cube = climate.update_cube(days=40)
        print("Куб обновлён до", cube["dates"][-1])
    else:
        cube = climate.build_cube()
        print("Куб:", cube["tmean"].shape, cube["dates"][0], cube["dates"][-1])
    meta = climate.daily_rasters(cube, n_days=30)
    print("Суточные растры за", len(meta["dates"]), "дней")
    print(f"Время: {time.time() - t0:.0f} с")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--csv", action="store_true")
    a = ap.parse_args()
    if a.probe:
        _t = time.time()
        probe()
        print(f"Время: {time.time() - _t:.0f} с")
    else:
        main(a.update, a.csv)