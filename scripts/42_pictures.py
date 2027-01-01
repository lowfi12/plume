from importlib import import_module

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import KDTree

from plume import io_tropomi, units
from plume.physics import along_wind

us = import_module("13_split_us")
train = import_module("30_train")
height = import_module("38_plume_height")

OUT = train.PROCESSED / "us_pictures.npz"
FACTS = [*train.FEATURES, "seen"]

DOWNWIND = np.arange(-18_750, 60_000, 2_500)
SIDE = np.arange(-38_750, 40_000, 2_500)
CELLS = np.stack(np.meshgrid(DOWNWIND, SIDE), axis=-1)


def against_split(downwind, side, no2, wind_m_s, kg_h):
    clean = (downwind < -5_000) | (np.abs(side) > 25_000)
    background = np.median(no2[clean])

    mol_s = units.no2_kg_to_mol(units.kg_per_h_to_kg_per_s(kg_h))
    expected = mol_s / (wind_m_s * 10_000)
    return (no2 - background) / expected


def make_picture(downwind, side, size, smoke):
    distance, nearest = KDTree(np.column_stack([downwind, side])).query(CELLS)
    has_data = distance < size[nearest]
    cells = np.where(has_data, smoke[nearest], 0)
    return np.stack([cells.clip(-5, 5), has_data])


def read_picture(image):
    path = us.IMAGES / image.plant / f"{image.time:%Y-%m}" / image.file
    lat, lon, no2 = io_tropomi.read(path)
    corner_x, corner_y = us.metres_from(us.SITES[image.plant], lat, lon)
    x, y = corner_x.mean(axis=1), corner_y.mean(axis=1)
    size = np.hypot(corner_x - x[:, None], corner_y - y[:, None]).max(axis=1)

    downwind, side = along_wind(x, y, image.plume_from)
    smoke = against_split(downwind, side, no2, image.wind_m_s, image.physics)
    return make_picture(downwind, side, size, smoke)


def report(pictures):
    smoke, has_data = pictures.sum(axis=0)
    usual = xr.DataArray(smoke / has_data, {"side": SIDE, "downwind": DOWNWIND})
    middle = usual.sel(side=slice(-5_000, 5_000))
    print(f"{len(pictures)} pictures, {pictures[:, 1].mean():.0%} of the cells have data")
    print(f"in the smoke: {middle.sel(downwind=slice(0, 20_000)).mean():.2f}")
    print(f"behind the plant: {middle.sel(downwind=slice(None, -10_000)).mean():.2f}")
    print(f"next to it: {usual.where(abs(usual.side) > 30_000).mean():.2f}")


def main():
    images = pd.read_csv(height.OUT, parse_dates=["time"])
    pictures = np.stack([read_picture(image) for image in images.itertuples()])
    guess = images["physics"] / images["seen"]
    np.savez_compressed(
        OUT,
        pictures=pictures.astype("float32"),
        facts=images[FACTS].to_numpy("float32"),
        answers=np.log(images["real_kg_h"] / guess).to_numpy("float32"),
        plants=images["plant"].to_numpy(str),
    )
    report(pictures)


if __name__ == "__main__":
    main()
