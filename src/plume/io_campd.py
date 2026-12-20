import calendar
import time

import pandas as pd
import requests

from plume import units

HOURLY_URL = "https://api.epa.gov/easey/streaming-services/emissions/apportioned/hourly"


def month_ranges(year):
    ranges = []
    for month in range(1, 13):
        last_day = calendar.monthrange(year, month)[1]
        ranges.append((month, f"{year}-{month:02d}-01", f"{year}-{month:02d}-{last_day:02d}"))
    return ranges

def fetch_hourly(facility_id, begin, end, api_key, attempts=5):
    for attempt in range(1, attempts + 1):
        response = requests.get(
            HOURLY_URL,
            params={"facilityId": facility_id, "beginDate": begin, "endDate": end},
            headers={"x-api-key": api_key},
            timeout=300,
        )
        if response.status_code != 429:
            response.raise_for_status()
            return response.text
        wait = 60 * attempt
        print(f"  EPA says slow down, waiting {wait} s (try {attempt} of {attempts})")
        time.sleep(wait)
    response.raise_for_status()


def plant_hourly(records):
    rows = pd.DataFrame(records)
    plant = rows.groupby(["facilityId", "date", "hour"], as_index=False).agg(
        nox_lbs=("noxMass", "sum"),
        gross_load_mw=("grossLoad", "sum"),
        units_running=("opTime", lambda t: (t > 0).sum()),
    )
    plant["nox_kg_h"] = units.lb_to_kg(plant["nox_lbs"])
    return plant.drop(columns="nox_lbs").rename(columns={"facilityId": "facility_id"})

