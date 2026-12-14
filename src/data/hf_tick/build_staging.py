"""Build the HF upload staging tree for the futures tick zips (no extraction, no copying).

Source layout (vendor download):
    <src>/YYYY/YYYYMM.zip                              monthly packs: YYYYMM/YYYYMMDD/<contract>_<date>.csv
    <src>/期货TICK赠送盘后更新/YYYYMM/YYYYMMDD.zip       daily packs:   <contract>_<date>.csv

Staging layout (symlinks into <src>):
    raw/monthly/YYYY/YYYYMM.zip
    raw/daily/YYYYMM/YYYYMMDD.zip     only days NOT already in a monthly pack
    meta/manifest.csv                 one row per zip: path, bytes, n_csv, n_days, first/last day
    meta/calendar.csv                 trading-day folders seen, with the zip that holds them
    meta/products.csv                 product code -> n days seen, first/last day
    meta/daily_dedup.csv              every daily zip: kept / duplicate-of-monthly / incomplete

A daily zip is skipped only if the monthly pack has the same day with the same set of
(file name, size); anything else is kept and reported.

    python build_staging.py --src ~/Downloads/tick数据 --out ~/hf_staging/cn-futures-tick
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import zipfile
from collections import defaultdict
from pathlib import Path

DAILY_DIR = "期货TICK赠送盘后更新"
CSV_RE = re.compile(r"^(?P<code>.+?)_(?P<day>\d{8})\.csv$")
PRODUCT_RE = re.compile(r"^([A-Za-z]+)")


def entries(path: Path):
    """[(decoded_name, size)] for files in a zip; names are GBK unless the UTF-8 flag is set."""
    out = []
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            if i.is_dir():
                continue
            n = i.filename
            if not i.flag_bits & 0x800:
                try:
                    n = n.encode("cp437").decode("gbk")
                except (UnicodeEncodeError, UnicodeDecodeError):
                    pass
            out.append((n, i.file_size))
    return out


def by_day(ents):
    days = defaultdict(dict)
    for n, s in ents:
        base = n.rsplit("/", 1)[-1]
        m = CSV_RE.match(base)
        if m:
            days[m["day"]][base] = s
    return days


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    src, out = a.src.expanduser(), a.out.expanduser()
    (out / "meta").mkdir(parents=True, exist_ok=True)

    manifest, calendar = [], []
    products = defaultdict(set)
    monthly_days: dict[str, dict] = {}

    monthly = sorted(src.glob("[12][0-9][0-9][0-9]/[12][0-9][0-9][0-9][01][0-9].zip"))
    for z in monthly:
        days = by_day(entries(z))
        rel = f"raw/monthly/{z.parent.name}/{z.name}"
        link(z, out / rel)
        monthly_days.update(days)
        for d, files in sorted(days.items()):
            calendar.append((d, rel))
            for f in files:
                m = PRODUCT_RE.match(f)
                if m:
                    products[m[1]].add(d)
        manifest.append((rel, z.stat().st_size, sum(len(v) for v in days.values()), len(days),
                         min(days, default=""), max(days, default="")))
        print(f"monthly {z.name}: {len(days)} days")

    dedup = []
    for z in sorted((src / DAILY_DIR).glob("*/*.zip")):
        day = z.stem
        try:
            days = by_day(entries(z))
        except zipfile.BadZipFile:
            dedup.append((str(z.relative_to(src)), day, "bad_zip", 0))
            continue
        files = days.get(day, {})
        other = sorted(set(days) - {day})
        if other:
            print(f"  note: {z.name} also holds days {other}")
        if day in monthly_days and monthly_days[day] == files:
            status = "duplicate_of_monthly"
        elif day in monthly_days:
            status = "differs_from_monthly"
        else:
            status = "kept"
        if status != "duplicate_of_monthly":
            rel = f"raw/daily/{day[:6]}/{z.name}"
            link(z, out / rel)
            manifest.append((rel, z.stat().st_size, sum(len(v) for v in days.values()), len(days),
                             min(days, default=""), max(days, default="")))
            for d in days:
                calendar.append((d, rel))
                for f in days[d]:
                    m = PRODUCT_RE.match(f)
                    if m:
                        products[m[1]].add(d)
        dedup.append((str(z.relative_to(src)), day, status, len(files)))
    for z in (src / DAILY_DIR).glob("*/*"):
        if z.suffix != ".zip" and z.is_file():
            dedup.append((str(z.relative_to(src)), "", "incomplete_download_skipped", 0))

    def write(name, header, rows):
        with open(out / "meta" / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    write("manifest.csv", ["path", "bytes", "n_csv", "n_days", "first_day", "last_day"], manifest)
    write("calendar.csv", ["trading_day_folder", "zip"], sorted(set(calendar)))
    write("products.csv", ["product", "n_days", "first_day", "last_day"],
          sorted((k, len(v), min(v), max(v)) for k, v in products.items()))
    write("daily_dedup.csv", ["daily_zip", "day", "status", "n_csv"], dedup)

    from collections import Counter
    print("daily status:", dict(Counter(r[2] for r in dedup)))
    tot = sum(r[1] for r in manifest)
    print(f"staged {len(manifest)} zips, {tot / 1e9:.1f} GB, {len(set(c[0] for c in calendar))} trading-day folders, "
          f"{len(products)} products -> {out}")


if __name__ == "__main__":
    main()
