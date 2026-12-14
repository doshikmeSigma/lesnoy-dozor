import argparse
import time
import zipfile

import cdsapi

from core.config import CLIMATE

DATASET = "cems-fire-historical-v1"
VARIABLES = [
    "build_up_index",
    "drought_code",
    "duff_moisture_code",
    "fine_fuel_moisture_code",
    "fire_daily_severity_rating",
    "fire_weather_index",
    "initial_fire_spread_index",
]
AREA = [65, 95, 50, 120]
MONTHS = [f"{m:02d}" for m in range(1, 13)]
DAYS = [f"{d:02d}" for d in range(1, 32)]


def fetch_year(client, year, out_dir):
    target = out_dir / f"fwi_{year}.nc"
    if target.exists() or (out_dir / f"fwi_{year}").exists():
        print(f"{year}: уже скачано, пропуск")
        return
    req = {
        "product_type": "reanalysis",
        "variable": VARIABLES,
        "dataset_type": "consolidated_dataset",
        "system_version": ["4_1"],
        "year": [str(year)],
        "month": MONTHS,
        "day": DAYS,
        "grid": "0.25/0.25",
        "data_format": "netcdf",
        "area": AREA,
    }
    tmp = out_dir / f"fwi_{year}.download"
    for attempt in range(3):
        try:
            client.retrieve(DATASET, req).download(str(tmp))
            break
        except Exception as e:
            if attempt == 2:
                raise
            print(f"{year}: {type(e).__name__}: {e}, повтор через {60 * (attempt + 1)} с")
            time.sleep(60 * (attempt + 1))
    if zipfile.is_zipfile(tmp):
        sub = out_dir / f"fwi_{year}"
        with zipfile.ZipFile(tmp) as z:
            names = z.namelist()
            z.extractall(sub)
        tmp.unlink()
        print(f"{year}: zip распакован в {sub}, файлов {len(names)}")
        return
    with tmp.open("rb") as f:
        head = f.read(4)
    if head == b"GRIB":
        grib = out_dir / f"fwi_{year}.grib"
        tmp.replace(grib)
        print(f"{year}: сервер вернул GRIB -> {grib}")
        return
    tmp.replace(target)
    print(f"{year}: {target.name}, {target.stat().st_size / 1e6:.1f} МБ")


def show_structure(out_dir):
    files = sorted(out_dir.rglob("*.nc"))
    if not files:
        print("NetCDF не найден, файлы:", [str(p) for p in out_dir.rglob("*") if p.is_file()])
        return
    import xarray as xr
    d = xr.open_dataset(files[0])
    print("Файл:", files[0])
    print(d)
    print("data_vars:", list(d.data_vars))
    print("coords:", dict(d.coords))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=2015)
    p.add_argument("--end", type=int, default=2016)
    a = p.parse_args()
    out_dir = CLIMATE / "fwi" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    t0 = time.time()
    for year in range(a.start, a.end + 1):
        fetch_year(client, year, out_dir)
    show_structure(out_dir)
    print(f"Готово за {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()