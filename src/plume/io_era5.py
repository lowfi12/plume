"""ERA5 wind data reader"""

import netCDF4
import pandas as pd

PRESSURE_DATASET = "reanalysis-era5-pressure-levels"
SURFACE_DATASET = "reanalysis-era5-single-levels"

PRESSURE_LEVELS = [700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000]
PRESSURE_VARIABLES = [
    "geopotential",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
]
SURFACE_VARIABLES = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_pressure",
    "geopotential",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "boundary_layer_height",
]


def overpass_time(path):
    """The middle time of one TROPOMI file"""
    with netCDF4.Dataset(path) as nc:
        texts = nc["PRODUCT/time_utc"][:].ravel()
    texts = [str(text) for text in texts if text]
    if not texts:
        return None
    times = pd.to_datetime(texts, utc=True, format="ISO8601").tz_localize(None)
    return times[len(times) // 2]


def hours_around(times):
    """Hour before and hour after overpass"""
    # i am so fucking exhausted bro
    hours = set()
    for time in times:
        before = time.floor("h")
        hours.add(before)
        hours.add(before + pd.Timedelta(hours=1))
    return sorted(hours)


def area_around(lat, lon):
    """North, west, south, east 0.25 degree grid (1 degree each way)"""
    lat = round(lat * 4) / 4
    lon = round(lon * 4) / 4
    return [lat + 1, lon - 1, lat - 1, lon + 1]


def era5_request(hours, area, variables, levels=None):
    """One month's request for the Climate Data Store."""
    months = {hour.strftime("%Y-%m") for hour in hours}
    if len(months) != 1:
        raise ValueError(f"one request covers one month, got {sorted(months)}")
    request = {
        "product_type": ["reanalysis"],
        "variable": variables,
        "year": [hours[0].strftime("%Y")],
        "month": [hours[0].strftime("%m")],
        "day": sorted({hour.strftime("%d") for hour in hours}),
        "time": sorted({hour.strftime("%H:00") for hour in hours}),
        "area": area,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    if levels is not None:
        request["pressure_level"] = [str(level) for level in levels]
    return request


def download(client, dataset, request, path):
    if path.exists():
        print(f"{path.name}: already here")
        return
    partial = path.with_suffix(".part")
    client.retrieve(dataset, request, str(partial))
    partial.rename(path)
    size = path.stat().st_size / 1e6
    with open(path.parent / "log.txt", "a") as log:
        log.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M} {path.name} {size:.2f} MB\n")
    print(f"{path.name}: {size:.2f} MB")
