import numpy as np
import pandas as pd
import requests

from plume import config, units

YEAR = 2021
PAGE_SIZE = 500
EARTH_RADIUS_KM = 6371.0088

NEIGHBOUR_RADIUS_KM = 60
MAX_NEIGHBOUR_FRACTION = 0.20
MIN_ANNUAL_MEAN_KG_H = 400
MIN_CITY_DISTANCE_KM = 60

LATITUDE_RANGE = (36, 48)
LONGITUDE_RANGE = (-113, -84.25)

EASEY = "https://api.epa.gov/easey"
EMISSIONS = f"{EASEY}/emissions-mgmt/emissions/apportioned/annual/by-facility"
FACILITIES = f"{EASEY}/facilities-mgmt/facilities/attributes"

CITIES = {
    "Albuquerque": (35.08, -106.65),
    "Chicago": (41.88, -87.63),
    "Cincinnati": (39.10, -84.51),
    "Denver": (39.74, -104.99),
    "Des Moines": (41.59, -93.62),
    "Detroit": (42.33, -83.05),
    "Grand Rapids": (42.96, -85.67),
    "Indianapolis": (39.77, -86.16),
    "Kansas City": (39.10, -94.58),
    "Knoxville": (35.96, -83.92),
    "Louisville": (38.25, -85.76),
    "Memphis": (35.15, -90.05),
    "Milwaukee": (43.04, -87.91),
    "Minneapolis": (44.98, -93.27),
    "Nashville": (36.16, -86.78),
    "Oklahoma City": (35.47, -97.52),
    "Omaha": (41.26, -95.94),
    "Salt Lake City": (40.76, -111.89),
    "St. Louis": (38.63, -90.20),
    "Tulsa": (36.15, -95.99),
    "Wichita": (37.69, -97.34),
}


def fetch_all(url, key):
    records = []
    page = 1
    while True:
        response = requests.get(
            url,
            params={"year": YEAR, "page": page, "perPage": PAGE_SIZE},
            headers={"X-Api-Key": key},
            timeout=180,
        )
        response.raise_for_status()
        batch = response.json()
        if isinstance(batch, dict):
            batch = batch["items"]
        records += batch
        if len(batch) < PAGE_SIZE:
            return pd.DataFrame(records)
        page += 1


def load_plants(key):
    emissions = fetch_all(EMISSIONS, key)
    emissions = emissions[emissions["noxMass"] >= 0]

    rows = fetch_all(FACILITIES, key)
    rows = rows.dropna(subset=["latitude", "longitude"])
    lat = rows["latitude"].round(5)
    lon = rows["longitude"].round(5)
    rows["location"] = list(zip(lat, lon))
    locations = rows.groupby("facilityId").agg(
        lat=("latitude", "median"),
        lon=("longitude", "median"),
        unit_count=("unitId", "nunique"),
        location_count=("location", "nunique"),
    )

    plants = emissions.merge(locations, on="facilityId", how="left", validate="one_to_one")
    without = plants["lat"].isna().sum()
    several = (plants["location_count"] > 1).sum()
    plants = plants.dropna(subset=["lat", "lon"])
    plants = plants.rename(columns={"facilityName": "name"})
    plants["annual_mean_kg_h"] = units.short_tons_to_kg(plants["noxMass"]) / (365 * 24)

    print(f"{len(plants)} facilities with usable coordinates")
    print(f"{without} facilities without coordinates")
    print(f"{several} facilities with multiple reported locations\n")
    return plants


def km_from(plant, lat, lon):
    lat1, lon1 = np.radians(plant["lat"]), np.radians(plant["lon"])
    lat2, lon2 = np.radians(lat), np.radians(lon)
    a = np.sin((lat2 - lat1) / 2) ** 2
    a += np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def look_around(plants):
    cities = pd.DataFrame(CITIES, index=["lat", "lon"]).T
    running = plants[plants["annual_mean_kg_h"] > 0]

    for index, plant in plants.iterrows():
        km = km_from(plant, running["lat"], running["lon"])
        near = running[(km <= NEIGHBOUR_RADIUS_KM) & (running.index != index)]
        plants.loc[index, "neighbours_kg_h"] = near["annual_mean_kg_h"].sum()
        plants.loc[index, "neighbour_count"] = len(near)

        km = km_from(plant, cities["lat"], cities["lon"])
        plants.loc[index, "nearest_reference_city"] = km.idxmin()
        plants.loc[index, "city_km"] = km.min()

    plants["neighbour_count"] = plants["neighbour_count"].astype(int)
    plants["neighbour_fraction"] = plants["neighbours_kg_h"] / plants["annual_mean_kg_h"]
    return plants


def main():
    key = config.get_secret("CAMPD_API_KEY")
    plants = load_plants(key)
    plants = look_around(plants)

    known = []
    for site in config.load_sites():
        if "facility_id" in site:
            known.append(site["facility_id"])

    found = plants[plants["annual_mean_kg_h"] > MIN_ANNUAL_MEAN_KG_H]
    found = found[found["lat"].between(*LATITUDE_RANGE)]
    found = found[found["lon"].between(*LONGITUDE_RANGE)]
    found = found[found["neighbour_fraction"] < MAX_NEIGHBOUR_FRACTION]
    found = found[found["city_km"] > MIN_CITY_DISTANCE_KM]
    found = found[~found["facilityId"].isin(known)]
    found = found.sort_values("annual_mean_kg_h", ascending=False)

    print(f"\n{len(plants)} CAMD facilities examined")
    print(f"{len(found)} new candidate facilities:\n")
    columns = [
        "facilityId",
        "name",
        "stateCode",
        "lat",
        "lon",
        "annual_mean_kg_h",
        "neighbours_kg_h",
        "neighbour_fraction",
        "neighbour_count",
        "nearest_reference_city",
        "city_km",
        "unit_count",
        "location_count",
    ]
    decimals = {
        "lat": 4,
        "lon": 4,
        "annual_mean_kg_h": 1,
        "neighbours_kg_h": 1,
        "neighbour_fraction": 3,
        "city_km": 1,
    }
    print(found[columns].round(decimals).to_string(index=False))


if __name__ == "__main__":
    main()
