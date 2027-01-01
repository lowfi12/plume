import re
from importlib import import_module

import netCDF4
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.stats import gmean

from plume import io_tropomi, two_plumes, units

rate = import_module("34_power")
height = import_module("38_plume_height")
minds = import_module("46_tropomiminds")
us = height.us

MOL_PER_M2 = 1e4 / 6.02214076e23
WEST = ["craig", "jim_bridger"]
MISSOURI = ["new_madrid", "thomas_hill"]
YEAR_GAP = 1.5


def find_minds(image):
    orbit = re.search(r"_(\d{5})_\d\d_", image.file)[1]
    folder = minds.RAW / image.plant / f"{image.time:%Y-%m}"
    return next(folder.glob(f"*-o*{orbit}_*.nc"), None)


def load_images():
    images = rate.add_power(pd.read_csv(height.OUT, parse_dates=["time"]))
    asked = images["plant"].isin(minds.PLANTS) & images["time"].dt.month.isin(minds.MONTHS)
    images = images[asked].copy()
    images["minds"] = [find_minds(image) for image in images.itertuples()]
    print(f"{images['minds'].isna().sum()} of {len(images)} images have no MINDS version")
    return images.dropna(subset=["minds"])


def values(variable):
    data = np.ma.filled(variable[:].astype(float), np.nan)
    return np.where(data < -1e20, np.nan, data)


def seen_share(pixel, pressure):
    has_air = np.isfinite(pixel.weights)
    metres = 8000 * np.log(pixel.ground / pressure[has_air])
    return height.smoke_seen(metres, pixel.weights[has_air]) / pixel.amf


def read_minds(path):
    with netCDF4.Dataset(path) as nc:
        places, science = nc["GEOLOCATION_DATA"], nc["SCIENCE_DATA"]
        pressure = values(places["ScatteringWeightPressure"])
        upwards = np.argsort(-pressure)
        weights = values(science["ScatteringWeight"]).reshape(-1, len(pressure))
        pixels = pd.DataFrame(
            {
                "lat": values(places["CornerLatitude"]).mean(axis=2).ravel(),
                "lon": values(places["CornerLongitude"]).mean(axis=2).ravel(),
                "no2": values(science["ColumnAmountNO2Trop"]).ravel() * MOL_PER_M2,
                "amf": values(science["AmfTrop"]).ravel(),
                "ground": values(nc["ANCILLARY_DATA/TerrainPressure"]).ravel(),
                "weights": list(weights[:, upwards]),
            }
        )

    pixels = pixels[np.isfinite(weights).sum(axis=1) > 5].dropna()
    pixels["seen"] = [seen_share(pixel, pressure[upwards]) for pixel in pixels.itertuples()]
    return pixels


def split(image, x, y, no2):
    place = [(two_plumes.PLANTS, two_plumes.PLANTS_WIDTH_M)]
    return two_plumes.split(x, y, no2, image.wind_m_s, image.wind_from, place)[0]


def measure(image):
    """Empty when fewer than 40 pixels are good in both versions"""
    lat, lon, old = io_tropomi.read(us.IMAGES / image.plant / f"{image.time:%Y-%m}" / image.file)
    lat, lon = lat.mean(axis=1), lon.mean(axis=1)
    new = read_minds(image.minds)

    distance, nearest = KDTree(new[["lat", "lon"]]).query(np.column_stack([lat, lon]))
    same = distance < 0.01
    new = new.iloc[nearest[same]]
    x, y = us.metres_from(us.SITES[image.plant], lat[same], lon[same])
    near = np.hypot(x, y) < 30_000
    if near.sum() < 40:
        return {}

    return {
        "old": split(image, x, y, old[same]),
        "new": split(image, x, y, new["no2"].to_numpy()),
        "new_seen": new["seen"][near].median(),
        "same_pixels": same.mean(),
    }


def kg_per_mwh(images, name, seen):
    kg_h = units.kg_per_s_to_kg_per_h(units.no2_mol_to_kg(images[name])).clip(lower=50)
    return kg_h / images[seen] / images["mw"]


def gap(share):
    return gmean(share[WEST]) / gmean(share[MISSOURI])


def main():
    images = load_images()
    measured = pd.DataFrame([measure(image) for image in images.itertuples()], images.index)
    images = images.join(measured).dropna(subset=["old"])
    print(f"{len(images)} of {len(measured)} pairs have enough pixels in both")

    images["real"] = images["real_kg_h"] / images["mw"]
    images["old_rate"] = kg_per_mwh(images, "old", "seen")
    images["new_rate"] = kg_per_mwh(images, "new", "new_seen")

    plants = images.groupby("plant")
    table = plants[["seen", "new_seen", "same_pixels"]].median()
    table["images"] = plants.size()
    table["old_%"], _ = height.score(images, "old_rate")
    table["new_%"], _ = height.score(images, "new_rate")
    print(table.round(2).to_string())

    old_gap, new_gap = gap(table["old_%"]), gap(table["new_%"])
    print(f"\nWest against Missouri: {old_gap:.2f} with the old images, {new_gap:.2f} with the new")
    print(f"for the whole year that makes {YEAR_GAP * new_gap / old_gap:.2f}, the mark is 1.30")


if __name__ == "__main__":
    main()
