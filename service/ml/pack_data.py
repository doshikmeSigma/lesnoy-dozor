import argparse
import zipfile
from pathlib import Path
from core.config import DATA, ROOT

EXCLUDE_PREFIXES = ("risk/static", "risk/jobs", "weather/jobs")
SLIM_PREFIXES = ("rasters/srtm", "climate/power")
EXCLUDE_NAMES = {"service.db", "cube_partial.npz"}


def wanted(p, slim):
    rel = p.relative_to(DATA).as_posix()
    if any(rel.startswith(x) for x in EXCLUDE_PREFIXES):
        return False
    if p.name in EXCLUDE_NAMES or "__pycache__" in rel:
        return False
    if slim and any(rel.startswith(x) for x in SLIM_PREFIXES):
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "release"))
    ap.add_argument("--slim", action="store_true")
    ap.add_argument("--part-mb", type=int, default=1400)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    zpath = out / "lesnoy-dozor-data.zip"
    files = [p for p in DATA.rglob("*") if p.is_file() and wanted(p, a.slim)]
    if not files:
        raise SystemExit(f"Нет данных в {DATA}. Сначала выполни python -m ml.run_all")
    raw = sum(p.stat().st_size for p in files)
    print(f"Файлов: {len(files)}, исходный объём: {raw / 1e9:.2f} ГБ")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for i, p in enumerate(files, 1):
            z.write(p, Path("data") / p.relative_to(DATA))
            if i % 200 == 0:
                print(f"  упаковано {i}/{len(files)}", flush=True)
    size = zpath.stat().st_size
    print(f"Архив: {size / 1e9:.2f} ГБ")
    part = a.part_mb * 1024 * 1024
    if size <= part:
        print("Дробление не требуется:", zpath.name)
        return
    n = 0
    with open(zpath, "rb") as f:
        while True:
            n += 1
            name = f"{zpath.name}.{n:03d}"
            written = 0
            with open(out / name, "wb") as g:
                while written < part:
                    buf = f.read(min(8 * 1024 * 1024, part - written))
                    if not buf:
                        break
                    g.write(buf)
                    written += len(buf)
            if written == 0:
                (out / name).unlink()
                n -= 1
                break
            print(f"  том {name}: {written / 1e9:.2f} ГБ")
    zpath.unlink()
    print(f"Готово: {n} том(ов) в {out}. Загрузи их в ассеты релиза GitHub.")


if __name__ == "__main__":
    main()