from importlib import import_module

import netCDF4
import numpy as np
import pandas as pd

us = import_module("13_split_us")

SITES = us.SITES | {"obiliq": {"lat": 42.685, "lon": 21.07}}
GROUND = [
    "PRODUCT/latitude",
    "PRODUCT/longitude",
    "PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_altitude",
    "PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_albedo_nitrogendioxide_window",
]


def read_ground(image):
    path = us.IMAGES / image.plant / f"{image.time:%Y-%m}" / image.file
    with netCDF4.Dataset(path) as nc:
        lat, lon, height, brightness = [np.ma.filled(nc[name][:], np.nan) for name in GROUND]
    x, y = us.metres_from(SITES[image.plant], lat, lon)
    near = np.hypot(x, y) < 30_000
    return np.nanmedian(height[near]), np.nanmedian(brightness[near])


def main():
    plants = pd.read_csv(us.PROCESSED / "us_split.csv", parse_dates=["time"])
    obiliq = pd.read_csv(us.PROCESSED / "obiliq_split.csv", parse_dates=["time"])
    images = pd.concat([plants, obiliq.assign(plant="obiliq")], ignore_index=True)

    images[["height", "brightness"]] = [read_ground(image) for image in images.itertuples()]
    ground = images[["plant", "file", "height", "brightness"]]
    ground.to_csv(us.PROCESSED / "ground.csv", index=False)

    running = images["real_kg_h"] > 100
    images["split_%"] = (100 * images["split"] / images["real_kg_h"]).where(running)
    table = images.groupby("plant")[["height", "brightness", "split_%"]].median()
    table["alone"] = [name != "obiliq" and not us.neighbours(SITES[name]) for name in table.index]

    table = table.sort_values("brightness", ascending=False)
    print(table.round({"height": 0, "brightness": 3, "split_%": 1}).to_string())


if __name__ == "__main__":
    main()
