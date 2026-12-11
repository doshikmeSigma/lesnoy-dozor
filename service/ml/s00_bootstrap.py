import argparse
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
import requests
from core.config import ROOT, DATA

REPO = os.getenv("LD_REPO", "doshikmeSigma/lesnoy-dozor")
PREFIX = "lesnoy-dozor-data.zip"
HEADERS = {"Accept": "application/vnd.github+json", "User-Agent": "lesnoy-dozor"}


def release_assets():
    r = requests.get(f"https://api.github.com/repos/{REPO}/releases/latest",
                     headers=HEADERS, timeout=60)
    if r.status_code == 404:
        raise SystemExit("Релиз с данными не найден. Создай его: python -m ml.pack_data")
    r.raise_for_status()
    items = [x for x in r.json().get("assets", []) if x["name"].startswith(PREFIX)]
    return sorted(items, key=lambda x: x["name"])


def download(url, dst):
    with requests.get(url, stream=True, timeout=600,
                      headers={"User-Agent": "lesnoy-dozor"}) as r:
        r.raise_for_status()
        done = 0
        with open(dst, "wb") as f:
            for chunk in r.iter_content(8 * 1024 * 1024):
                f.write(chunk)
                done += len(chunk)
                print(f"\r  {done / 1e9:.2f} ГБ", end="", flush=True)
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if (DATA / "geo" / "region.geojson").exists() and not a.force:
        print(f"Данные уже на месте: {DATA}. Обновление климата: python -m ml.s05_climate --update")
        return
    items = release_assets()
    if not items:
        raise SystemExit("В релизе нет ассетов lesnoy-dozor-data.zip*")
    tmp = Path(tempfile.mkdtemp())
    zpath = tmp / "data.zip"
    try:
        with open(zpath, "wb") as out:
            for x in items:
                print(f"Скачиваю {x['name']} ({x['size'] / 1e9:.2f} ГБ)")
                p = tmp / x["name"]
                download(x["browser_download_url"], p)
                with open(p, "rb") as f:
                    shutil.copyfileobj(f, out, 8 * 1024 * 1024)
                p.unlink()
        print("Распаковка…")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(ROOT)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"Готово: {DATA}")
    print("Далее: python -m ml.s05_climate --update")


if __name__ == "__main__":
    main()