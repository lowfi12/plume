"""ERA5 wind for every overpass"""

import argparse

import cdsapi
import pandas as pd

from plume import config, io_era5

TROPOMI = config.REPO_ROOT / "data" / "raw" / "tropomi" / "obiliq"
RAW = config.REPO_ROOT / "data" / "raw" / "era5" / "obiliq"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="July 2021 only")
    args = parser.parse_args()

    finished = sorted(TROPOMI.glob("*/done.txt"))
    if args.test:
        finished = sorted(TROPOMI.glob("2021-07/done.txt"))
    print(f"{len(finished)} finished TROPOMI months")
    if not finished:
        raise SystemExit(f"no done.txt found under {TROPOMI}")

    RAW.mkdir(parents=True, exist_ok=True)
    url = config.get_secret("CDSAPI_URL")
    key = config.get_secret("CDSAPI_KEY")
    client = cdsapi.Client(url=url, key=key)

    kosova_a, kosova_b = config.sites_with_role("target")
    lat = (kosova_a["lat"] + kosova_b["lat"]) / 2
    lon = (kosova_a["lon"] + kosova_b["lon"]) / 2
    area = io_era5.area_around(lat, lon)
    this_month = f"{pd.Timestamp.now():%Y-%m}"

    for done in finished:
        folder = done.parent
        times = []
        for path in sorted(folder.glob("*.nc*")):
            time = io_era5.overpass_time(path)
            if time is not None:
                times.append(time)
        if not times:
            print(f"{folder.name}: no overpass times, skipped")
            continue
        month = f"{times[0]:%Y-%m}"
        if month == this_month:
            print(f"{month}: not over yet, skipped")
            continue
        hours = io_era5.hours_around(times)
        print(f"{month}: {len(times)} overpasses")

        variables = io_era5.PRESSURE_VARIABLES
        request = io_era5.era5_request(hours, area, variables, io_era5.PRESSURE_LEVELS)
        io_era5.download(client, io_era5.PRESSURE_DATASET, request, RAW / f"{month}_pressure.nc")

        request = io_era5.era5_request(hours, area, io_era5.SURFACE_VARIABLES)
        io_era5.download(client, io_era5.SURFACE_DATASET, request, RAW / f"{month}_surface.nc")


if __name__ == "__main__":
    main()
