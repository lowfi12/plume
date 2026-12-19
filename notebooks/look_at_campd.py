import pandas as pd
import requests

from plume.config import get_secret

KEY = get_secret("CAMPD_API_KEY")
BASE = "https://api.epa.gov/easey/streaming-services"
WANTED = [
    "Hunter",
    "Huntington",
    "Intermountain",
    "Thomas Hill",
    "New Madrid",
    "Labadie",
    "Miami Fort",
    "Coal Creek",
    "Antelope Valley",
    "Milton R",
    "Leland Olds",
    "Coyote",
]

# 1. find our plants: their ID numbers and coordinates
r = requests.get(
    f"{BASE}/facilities/attributes",
    params={"api_key": KEY, "year": 2021, "stateCode": "UT|MO|OH|ND"},
    timeout=300,
)
r.raise_for_status()
facilities = pd.DataFrame(r.json())
print(sorted(facilities.columns))

mine = facilities[facilities["facilityName"].str.contains("|".join(WANTED), case=False)]
show = [
    c for c in ["facilityId", "facilityName", "stateCode", "latitude", "longitude"] if c in mine
]
print(mine[show].drop_duplicates().to_string(index=False))

# 2. one day of hourly data from the first plant, to see the fields and units
first_id = int(mine["facilityId"].iloc[0])
r = requests.get(
    f"{BASE}/emissions/apportioned/hourly",
    params={
        "api_key": KEY,
        "beginDate": "2021-07-01",
        "endDate": "2021-07-01",
        "facilityId": first_id,
    },
    timeout=300,
)
r.raise_for_status()
print(r.headers.get("X-Field-Mappings"))
hourly = pd.DataFrame(r.json())
cols = [
    c
    for c in ["facilityName", "unitId", "date", "hour", "opTime", "grossLoad", "noxMass"]
    if c in hourly
]
print(hourly[cols].head(12).to_string(index=False))
