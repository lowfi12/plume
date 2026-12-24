import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from plume import config, units

YEAR = 2021
PAGE_SIZE = 500
EARTH_RADIUS_KM = 6371.0088
CHUNK_SIZE = 256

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


def new_session():
    session = requests.Session()
    retries = Retry(
        total=4,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def fetch_all(session, url, key):
    records = []
    page = 1

    while True:
        response = session.get(
            url,
            params={"year": YEAR, "page": page, "perPage": PAGE_SIZE},
            headers={"X-Api-Key": key},
            timeout=(10, 180),
        )
        response.raise_for_status()

        payload = response.json()

        if isinstance(payload, dict):
            batch = payload.get("items")
            if batch is None:
                raise ValueError(f"Unexpected response from {url}")
        elif isinstance(payload, list):
            batch = payload
        else:
            raise TypeError(f"Unexpected response from {url}")

        if not isinstance(batch, list):
            raise TypeError(f"Invalid records from {url}")

        records.extend(batch)

        if len(batch) < PAGE_SIZE:
            break

        page += 1

    return pd.DataFrame.from_records(records)


def load_plants(session, key):
    emissions = fetch_all(session, EMISSIONS, key)
    attributes = fetch_all(session, FACILITIES, key)

    required_emissions = {
        "facilityId",
        "facilityName",
        "stateCode",
        "year",
        "noxMass",
    }
    required_attributes = {
        "facilityId",
        "unitId",
        "year",
        "latitude",
        "longitude",
    }

    missing = required_emissions - set(emissions.columns)
    if missing:
        raise ValueError(f"Missing emissions columns: {sorted(missing)}")

    missing = required_attributes - set(attributes.columns)
    if missing:
        raise ValueError(f"Missing facility columns: {sorted(missing)}")

    emissions["facilityId"] = pd.to_numeric(emissions["facilityId"], errors="coerce").astype(
        "Int64"
    )
    emissions["year"] = pd.to_numeric(emissions["year"], errors="coerce")
    emissions["noxMass"] = pd.to_numeric(emissions["noxMass"], errors="coerce")

    attributes["facilityId"] = pd.to_numeric(attributes["facilityId"], errors="coerce").astype(
        "Int64"
    )
    attributes["year"] = pd.to_numeric(attributes["year"], errors="coerce")
    attributes["latitude"] = pd.to_numeric(attributes["latitude"], errors="coerce")
    attributes["longitude"] = pd.to_numeric(attributes["longitude"], errors="coerce")

    emissions = emissions.loc[emissions["year"].eq(YEAR) & emissions["noxMass"].ge(0)].dropna(
        subset=["facilityId", "noxMass"]
    )

    attributes = attributes.loc[attributes["year"].eq(YEAR)].dropna(
        subset=["facilityId", "latitude", "longitude"]
    )

    if emissions["facilityId"].duplicated().any():
        raise ValueError("Expected one annual emissions record per facility.")

    valid_coordinates = attributes["latitude"].between(-90, 90) & attributes["longitude"].between(
        -180, 180
    )
    attributes = attributes.loc[valid_coordinates].copy()

    if attributes.empty:
        raise ValueError("No usable facility coordinates were returned.")

    attributes["location"] = list(
        zip(
            attributes["latitude"].round(5),
            attributes["longitude"].round(5),
        )
    )

    locations = (
        attributes.groupby("facilityId")
        .agg(
            lat=("latitude", "median"),
            lon=("longitude", "median"),
            unit_count=("unitId", "nunique"),
            location_count=("location", "nunique"),
        )
        .reset_index()
    )

    plants = emissions.merge(
        locations,
        on="facilityId",
        how="left",
        validate="one_to_one",
    )

    missing_locations = plants["lat"].isna().sum()
    multiple_locations = plants["location_count"].gt(1).sum()

    plants = plants.dropna(subset=["lat", "lon"]).copy()

    hours = (pd.Timestamp(YEAR + 1, 1, 1) - pd.Timestamp(YEAR, 1, 1)).total_seconds() / 3600

    plants["annual_nox_kg"] = units.short_tons_to_kg(plants["noxMass"])
    plants["annual_mean_kg_h"] = plants["annual_nox_kg"] / hours

    plants = plants.rename(columns={"facilityName": "name"})

    print(f"{len(plants)} facilities with usable coordinates")
    print(f"{missing_locations} facilities without coordinates")
    print(f"{multiple_locations} facilities with multiple reported locations\n")

    return plants


def pairwise_km(left, right):
    lat1 = np.radians(left[:, 0])[:, None]
    lon1 = np.radians(left[:, 1])[:, None]
    lat2 = np.radians(right[:, 0])[None, :]
    lon2 = np.radians(right[:, 1])[None, :]

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    a = np.clip(a, 0, 1)

    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def look_around(plants):
    coordinates = plants[["lat", "lon"]].to_numpy(dtype=float)
    rates = plants["annual_mean_kg_h"].to_numpy(dtype=float)

    neighbour_rates = np.zeros(len(plants))
    neighbour_counts = np.zeros(len(plants), dtype=int)

    for start in range(0, len(plants), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, len(plants))

        distances = pairwise_km(coordinates[start:stop], coordinates)
        nearby = distances <= NEIGHBOUR_RADIUS_KM

        nearby[
            np.arange(stop - start),
            np.arange(start, stop),
        ] = False

        nearby &= rates[None, :] > 0

        neighbour_rates[start:stop] = nearby @ rates
        neighbour_counts[start:stop] = nearby.sum(axis=1)

    neighbour_fraction = np.divide(
        neighbour_rates,
        rates,
        out=np.full(len(plants), np.nan),
        where=rates > 0,
    )

    city_names = list(CITIES)
    city_coordinates = np.array(list(CITIES.values()), dtype=float)

    city_distances = pairwise_km(coordinates, city_coordinates)
    closest_city = city_distances.argmin(axis=1)

    return plants.assign(
        neighbours_kg_h=neighbour_rates,
        neighbour_count=neighbour_counts,
        neighbour_fraction=neighbour_fraction,
        nearest_reference_city=[city_names[index] for index in closest_city],
        city_km=city_distances.min(axis=1),
    )


def main():
    key = config.get_secret("CAMPD_API_KEY")

    with new_session() as session:
        plants = load_plants(session, key)

    plants = look_around(plants)

    existing = {
        str(site["facility_id"])
        for site in config.load_sites()
        if site.get("facility_id") is not None
    }

    in_domain = plants["lat"].between(*LATITUDE_RANGE) & plants["lon"].between(*LONGITUDE_RANGE)

    isolated = plants["neighbour_fraction"].lt(MAX_NEIGHBOUR_FRACTION) & plants["city_km"].gt(
        MIN_CITY_DISTANCE_KM
    )

    new = ~plants["facilityId"].astype(str).isin(existing)

    found = plants.loc[
        in_domain & isolated & new & plants["annual_mean_kg_h"].gt(MIN_ANNUAL_MEAN_KG_H)
    ].copy()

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

    found = found.sort_values("annual_mean_kg_h", ascending=False)

    print(f"\n{len(plants)} CAMD facilities examined")
    print(f"{len(found)} new candidate facilities:\n")

    print(
        found[columns]
        .round(
            {
                "lat": 4,
                "lon": 4,
                "annual_mean_kg_h": 1,
                "neighbours_kg_h": 1,
                "neighbour_fraction": 3,
                "city_km": 1,
            }
        )
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
