import argparse
import os
import time
from pathlib import Path

import numpy as np
import requests

from core.config import DATA

OUT = DATA / "fires" / "viirs" / "raw"
URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{source}/{area}/{days}/{date}"
AREA = "95,50,120,65"
SOURCES = {"VIIRS_SNPP_SP": ("2015-01-01", "2025-12-31"),
           "VIIRS_NOAA20_SP": ("2018-01-01", "2025-12-31")}


def get_key(cli):
    key = cli or os.getenv("FIRMS_MAP_KEY")
    if not key:
        p = Path(__file__).resolve().parents[1] / ".firms_map_key"
        if p.exists():
            key = p.read_text(encoding="utf-8").strip()
    if not key:
        raise RuntimeError("Нет MAP_KEY: $env:FIRMS_MAP_KEY='...' или файл service/.firms_map_key")
    return key.strip()


def chunks(start, end, step=5):
    s = np.datetime64(start, "D")
    e = np.datetime64(end, "D")
    out = []
    while s <= e:
        t = min(s + np.timedelta64(step - 1, "D"), e)
        out.append((str(s), int((t - s).astype(int)) + 1))
        s = t + np.timedelta64(1, "D")
    return out


def fetch(key, source, date, days, dest):
    url = URL.format(key=key, source=source, area=AREA, days=days, date=date)
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=120)
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 200:
            txt = r.text
            low = txt[:200].lower()
            if "invalid" in low or "error" in low or "exceeded" in low:
                raise RuntimeError(f"FIRMS: {txt[:200]}")
            dest.write_text(txt, encoding="utf-8")
            return max(0, txt.count("\n") - 1)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(30 * (attempt + 1))
            continue
        raise RuntimeError(f"FIRMS HTTP {r.status_code}: {r.text[:200]}")
    raise RuntimeError("FIRMS недоступен")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="")
    a = ap.parse_args()
    key = get_key(a.key)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    total = 0
    for source, (start, end) in SOURCES.items():
        cs = chunks(start, end)
        done = 0
        for date, days in cs:
            dest = OUT / f"{source}_{date}.csv"
            if dest.exists():
                continue
            n = fetch(key, source, date, days, dest)
            total += n
            done += 1
            if done % 50 == 0:
                print(f"  {source}: {done}/{len(cs)} чанков, строк ~{total}, "
                      f"{time.time() - t0:.0f} с", flush=True)
            time.sleep(0.2)
        print(f"{source}: готово, чанков {len(cs)}", flush=True)
    print(f"Итого новых строк ~{total}, время {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()