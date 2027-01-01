from importlib import import_module

import numpy as np
import pandas as pd
import xarray as xr

us = import_module("13_split_us")
train = import_module("30_train")
rate = import_module("34_power")

OUT = train.PROCESSED / "us_seen.csv"
HEIGHTS_M = [240, 390, 590, 850]
SMOKE = [0.08, 0.46, 0.29, 0.17]


def smoke_seen(height, kernel):
    return (np.interp(HEIGHTS_M, height, kernel) * SMOKE).sum()


def seen_share(image):
    path = us.IMAGES / image.plant / f"{image.time:%Y-%m}" / image.file
    file = xr.open_dataset(path, group="PRODUCT")
    inputs = xr.open_dataset(path, group="PRODUCT/SUPPORT_DATA/INPUT_DATA")

    ground = inputs["surface_pressure"]
    pressure = file["tm5_constant_a"] + file["tm5_constant_b"] * ground
    height = 8000 * np.log(ground / pressure.mean("vertices"))
    seen = xr.apply_ufunc(
        smoke_seen,
        height,
        file["averaging_kernel"],
        input_core_dims=[["layer"], ["layer"]],
        vectorize=True,
    )
    seen = seen * file["air_mass_factor_total"] / file["air_mass_factor_troposphere"]

    x, y = us.metres_from(us.SITES[image.plant], file["latitude"], file["longitude"])
    near = (np.hypot(x, y) < 30_000) & (file["qa_value"] >= 0.75)
    share = seen.where(near).median().item()
    file.close()
    inputs.close()
    return share


def score(images, name):
    plants = images.groupby("plant")[[name, "real"]].median()
    share = plants[name] / plants["real"]
    error = {}
    for plant, rows in images.groupby("plant"):
        usual = share.drop(plant).median()
        guess = plants.loc[plant, name] / usual * rows["mw"]
        percent = 100 * guess / rows["real_kg_h"]
        error[plant] = (percent - 100).abs().median()
    return 100 * share, pd.Series(error)


def main():
    if not OUT.exists():
        images = pd.read_csv(train.PROCESSED / "us_predictions.csv", parse_dates=["time"])
        images["seen"] = [seen_share(image) for image in images.itertuples()]
        images.to_csv(OUT, index=False)

    images = rate.add_power(pd.read_csv(OUT, parse_dates=["time"]))
    images["real"] = images["real_kg_h"] / images["mw"]
    images["split_rate"] = images["physics"] / images["mw"]
    images["height_rate"] = images["split_rate"] / images["seen"]

    table = images.groupby("plant")[["seen"]].median()
    table["split_rate_%"], table["split_rate_error"] = score(images, "split_rate")
    table["height_rate_%"], table["height_rate_error"] = score(images, "height_rate")
    table = table.sort_values("seen")
    table.loc["average"] = table.mean()
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
