import argparse
import json
import time
from datetime import datetime

import pandas as pd

from plume import config, io_campd

RAW = config.REPO_ROOT / "data" / "raw" / "campd"
PROCESSED = config.REPO_ROOT / "data" / "processed"
LOG = RAW / "download_log.txt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2021)
    parser.add_argument("--test", action="store_true", help="one plant, one month only")
    args = parser.parse_args()

    key = config.get_secret("CAMPD_API_KEY")
    sites = [s for s in config.load_sites() if s["role"] in ("train", "cluster")]
    months = io_campd.month_ranges(args.year)
    if args.test:
        sites, months = sites[:1], months[6:7]

    RAW.mkdir(parents=True, exist_ok=True)
    for site in sites:
        for month, begin, end in months:
            path = RAW / f"{site['facility_id']}_{args.year}-{month:02d}.json"
            if path.exists():
                continue
            text = io_campd.fetch_hourly(site["facility_id"], begin, end, key)
            path.write_text(text)
            rows = len(json.loads(text))
            with open(LOG, "a") as log:
                log.write(
                    f"{datetime.now().isoformat(timespec='seconds')}  {path.name}  {rows} rows\n"
                )
            print(f"{site['name']:<16} {begin[:7]}  {rows} rows")
            time.sleep(2)  # EPA bitching so we fix with this :3

    tables = []
    for path in sorted(RAW.glob(f"*_{args.year}-*.json")):
        records = json.loads(path.read_text())
        if records:
            tables.append(io_campd.plant_hourly(records))
    hourly = pd.concat(tables, ignore_index=True)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / f"campd_hourly_{args.year}.parquet"
    hourly.to_parquet(out, index=False)

    names = {s["facility_id"]: s["name"] for s in config.load_sites() if "facility_id" in s}
    summary = hourly.groupby("facility_id").agg(
        hours=("hour", "size"), mean_nox_kg_h=("nox_kg_h", "mean")
    )
    summary.index = summary.index.map(names)
    print(summary.round(1).to_string())
    print(f"\nSaved {len(hourly)} plant-hours to {out}")


if __name__ == "__main__":
    main()
