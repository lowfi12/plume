import sys

import cdsapi

from plume import config, io_era5

TROPOMI = config.REPO_ROOT / "data" / "raw" / "tropomi"
RAW = config.REPO_ROOT / "data" / "raw" / "era5" / "us"
PLANTS = config.sites_with_role("train") + config.sites_with_role("cluster")


def us_area():
    """This is a box that holds all US plants with some room to spare for security"""
    lats = [plant["lat"] for plant in PLANTS]
    lons = [plant["lon"] for plant in PLANTS]
    north, _, _, east = io_era5.area_around(max(lats), max(lons))
    _, west, south, _ = io_era5.area_around(min(lats), min(lons))
    return [north, west, south, east]


def daytime_hours(month):
    times = []
    for path in TROPOMI.glob(f"*/{month}/*.nc"):
        if "obiliq" in path.parts:
            continue
        time = io_era5.overpass_time(path)
        if time is not None and time.hour >= 14:
            times.append(time)
    print(f"{month}: {len(times)} daytime images")
    return io_era5.hours_around(times)


def main():
    months = range(1, 13)
    if "--test" in sys.argv:
        months = [7]

    RAW.mkdir(parents=True, exist_ok=True)
    url = config.get_secret("CDSAPI_URL")
    key = config.get_secret("CDSAPI_KEY")
    client = cdsapi.Client(url=url, key=key)
    area = us_area()

    for number in months:
        month = f"2021-{number:02}"
        hours = daytime_hours(month)

        variables = io_era5.PRESSURE_VARIABLES
        request = io_era5.era5_request(hours, area, variables, io_era5.PRESSURE_LEVELS)
        io_era5.download(client, io_era5.PRESSURE_DATASET, request, RAW / f"{month}_pressure.nc")

        request = io_era5.era5_request(hours, area, io_era5.SURFACE_VARIABLES)
        io_era5.download(client, io_era5.SURFACE_DATASET, request, RAW / f"{month}_surface.nc")
    print("done")


if __name__ == "__main__":
    main()
