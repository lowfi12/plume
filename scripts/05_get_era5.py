"""ERA5 wind for every overpass"""

import argparse

import cdsapi
import pandas as pd

from plume import config, io_era5

TROPOMI = config.REPO_ROOT / "data" / "raw" / "tropomi" / "obiliq"
RAW = config.REPO_ROOT / "data" / "raw" / "era5" / "obiliq"


def download(client, dataset, request, path):
    """Fetch one file, unless it is already here."""
    if path.exists():
        print(f"{path.name}: already here")
        return
    partial = path.with_suffix(".part")
    client.retrieve(dataset, request, str(partial))
    partial.rename(path)
    size = path.stat().st_size / 1e6
    with open(RAW / "log.txt", "a") as log:
        log.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M} {path.name} {size:.2f} MB\n")
    print(f"{path.name}: {size:.2f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="July 2021 only")
    args = parser.parse_args()

    folders = sorted(path.parent for path in TROPOMI.glob("*/done.txt"))
    if args.test:
        folders = [folder for folder in folders if folder.name == "2021-07"]
    print(f"{len(folders)} finished TROPOMI months")
    if not folders:
        raise SystemExit(f"no done.txt found under {TROPOMI}")

    RAW.mkdir(parents=True, exist_ok=True)
    targets = config.sites_with_role("target")
    lat = sum(site["lat"] for site in targets) / len(targets)
    lon = sum(site["lon"] for site in targets) / len(targets)
    area = io_era5.area_around(lat, lon)

    client = cdsapi.Client(url=config.get_secret("CDSAPI_URL"), key=config.get_secret("CDSAPI_KEY"))
    this_month = pd.Timestamp.now().strftime("%Y-%m")

    for folder in folders:
        times = [io_era5.overpass_time(path) for path in sorted(folder.glob("*.nc*"))]
        times = [time for time in times if time is not None]
        if not times:
            print(f"{folder.name}: no overpass times, skipped")
            continue
        month = times[0].strftime("%Y-%m")
        if month == this_month:
            print(f"{month}: not over yet, skipped")
            continue
        hours = io_era5.hours_around(times)
        print(f"{month}: {len(times)} overpasses")
        download(
            client,
            io_era5.PRESSURE_DATASET,
            io_era5.era5_request(hours, area, io_era5.PRESSURE_VARIABLES, io_era5.PRESSURE_LEVELS),
            RAW / f"{month}_pressure.nc",
        )
        download(
            client,
            io_era5.SURFACE_DATASET,
            io_era5.era5_request(hours, area, io_era5.SURFACE_VARIABLES),
            RAW / f"{month}_surface.nc",
        )


if __name__ == "__main__":
    main()
