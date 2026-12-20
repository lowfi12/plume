import math
from datetime import datetime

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