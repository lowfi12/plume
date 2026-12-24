import sys

import cdsapi

from plume import config, io_era5

TROPOMI = config.REPO_ROOT / "data" / "raw" / "tropomi"
RAW = config.REPO_ROOT / "data" / "raw" / "era5" / "us"
PLANTS = [site for site in config.load_sites() if site["role"] in ("train", "cluster")]
MONTHS = ["2021-07"] if "--test" in sys.argv else [f"2021-{month:02}" for month in range(1, 13)]


def us_area():
    """This is a box that holds all US plants with some room to spare for security"""
    lats = [plant["lat"] for plant in PLANTS]
    lons = [plant["lon"] for plant in PLANTS]
    north, _, _, east = io_era5.area_around(max(lats), max(lons))
    _, west, south, _ = io_era5.area_around(min(lats), min(lons))
    return [north, west, south, east]


def daytime_hours(month):
    paths = [path for path in TROPOMI.glob(f"*/{month}/*.nc") if "obiliq" not in path.parts]
    times = [io_era5.overpass_time(path) for path in paths]
    times = [time for time in times if time is not None and time.hour >= 14]
    print(f"{month}: {len(times)} daytime images")
    return io_era5.hours_around(times)


def download(client, dataset, request, path):
    if path.exists():
        return
    partial = path.with_suffix(".part")
    client.retrieve(dataset, request, str(partial))
    partial.rename(path)
    print(f"{path.name}: {path.stat().st_size / 1e6:.0f} MB")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client(url=config.get_secret("CDSAPI_URL"), key=config.get_secret("CDSAPI_KEY"))
    area = us_area()
    for month in MONTHS:
        hours = daytime_hours(month)
        pressure = io_era5.era5_request(
            hours, area, io_era5.PRESSURE_VARIABLES, io_era5.PRESSURE_LEVELS
        )
        surface = io_era5.era5_request(hours, area, io_era5.SURFACE_VARIABLES)
        download(client, io_era5.PRESSURE_DATASET, pressure, RAW / f"{month}_pressure.nc")
        download(client, io_era5.SURFACE_DATASET, surface, RAW / f"{month}_surface.nc")
    print("done")


if __name__ == "__main__":
    main()
