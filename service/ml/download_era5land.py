import argparse
import time
import zipfile

import cdsapi

from core.config import CLIMATE

DATASET = "derived-era5-land-daily-statistics"
OUT = CLIMATE / "era5land" / "raw"
AREA = [65, 95, 50, 120]
DAYS = [f"{d:02d}" for d in range(1, 32)]
VARS_MEAN = [
    "2m_dewpoint_temperature",
    "2m_temperature",
    "skin_temperature",
    "snow_cover",
    "snow_depth",
    "snow_depth_water_equivalent",
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
]
VARS_MAX = ["2m_temperature", "skin_temperature"]


def fetch(client, stat, variables, year, month, dest):
    if dest.exists() or dest.with_suffix("").exists():
        return None
    req = {
        "variable": variables,
        "year": str(year),
        "month": f"{month:02d}",
        "day": DAYS,
        "daily_statistic": stat,
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": AREA,
    }
    tmp = dest.with_suffix(".download")
    for attempt in range(3):
        try:
            client.retrieve(DATASET, req).download(str(tmp))
            break
        except Exception as e:
            if attempt == 2:
                raise
            print(f"{stat} {year}-{month:02d}: {type(e).__name__}: {e}, повтор", flush=True)
            time.sleep(60 * (attempt + 1))
    if zipfile.is_zipfile(tmp):
        sub = dest.with_suffix("")
        with zipfile.ZipFile(tmp) as z:
            z.extractall(sub)
        tmp.unlink()
        print(f"{stat} {year}-{month:02d}: zip -> {sub.name}/", flush=True)
        return sub
    tmp.replace(dest)
    print(f"{stat} {year}-{month:02d}: {dest.name} {dest.stat().st_size / 1e6:.1f} МБ", flush=True)
    return dest


def show_structure():
    files = sorted(OUT.rglob("*.nc"))
    if not files:
        return
    import xarray as xr
    d = xr.open_dataset(files[0])
    print("=== STRUCTURE ===", flush=True)
    print("Файл:", files[0], flush=True)
    print(d, flush=True)
    print("data_vars:", list(d.data_vars), flush=True)
    print("coords:", list(d.coords), flush=True)
    print("=================", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2015)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--max", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if sorted(OUT.rglob("*.nc")):
        show_structure()
    client = cdsapi.Client()
    t0 = time.time()
    shown = bool(sorted(OUT.rglob("*.nc")))
    total = (a.end - a.start + 1) * 12
    done = 0
    for year in range(a.start, a.end + 1):
        for month in range(1, 13):
            r = fetch(client, "daily_mean", VARS_MEAN, year, month,
                      OUT / f"mean_{year}_{month:02d}.nc")
            if a.max:
                fetch(client, "daily_maximum", VARS_MAX, year, month,
                      OUT / f"max_{year}_{month:02d}.nc")
            done += 1
            if r is not None and not shown:
                show_structure()
                shown = True
            if done % 6 == 0:
                print(f"прогресс {done}/{total} месяцев, {time.time() - t0:.0f} с", flush=True)
    if not shown:
        show_structure()
    print(f"Готово за {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main()