import math
from datetime import datetime

import netCDF4
import numpy as np
from harmony import BBox, Collection, Request

COLLECTION = "C2089270961-GES_DISC"
FIRST_DAY = datetime(2019, 8, 6)
KM_PER_DEG_LAT = 111.32


def box_around(lat, lon, half_width_km=80):
    dlat = half_width_km / KM_PER_DEG_LAT
    dlon = half_width_km / (KM_PER_DEG_LAT * math.cos(math.radians(lat)))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def months_between(start, end):
    months = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        months.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def month_request(box, year, month):
    start = max(datetime(year, month, 1), FIRST_DAY)
    stop = datetime(year + 1, 1, 1) if month == 12 else datetime(year, month + 1, 1)
    return Request(
        collection=Collection(id=COLLECTION),
        spatial=BBox(*box),
        temporal={"start": start, "stop": stop},
    )


def read(path):
    with netCDF4.Dataset(path) as nc:
        product = nc["PRODUCT"]
        places = nc["PRODUCT/SUPPORT_DATA/GEOLOCATIONS"]
        no2 = np.ma.filled(product["nitrogendioxide_tropospheric_column"][:], np.nan).ravel()
        quality = np.ma.filled(product["qa_value"][:], 0).ravel()
        lat = np.ma.filled(places["latitude_bounds"][:], np.nan).reshape(-1, 4)
        lon = np.ma.filled(places["longitude_bounds"][:], np.nan).reshape(-1, 4)
    good = (quality >= 0.75) & np.isfinite(no2) & np.isfinite(lat).all(axis=1)
    return lat[good], lon[good], no2[good]


def pixels_near(lat, lon):
    near_lat = abs(lat.mean(axis=1) - 42.685) < 0.27
    near_lon = abs(lon.mean(axis=1) - 21.07) < 0.37
    return (near_lat & near_lon).sum()
