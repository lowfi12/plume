from importlib import import_module

import numpy as np
import pandas as pd
import xarray as xr

hours = import_module("33_check_hours")
height = import_module("38_plume_height")
obiliq = import_module("39_obiliq")

us = height.us


def slope(images):
    share = np.log(images["physics"] / images["real_kg_h"])
    seen = np.log(images["seen"])
    plants = pd.get_dummies(images["plant"])
    months = pd.get_dummies(images["time"].dt.month)

    parts = np.column_stack([seen, plants, months])
    fit = np.linalg.lstsq(parts.astype(float), share, rcond=None)[0]
    return fit[0]


def slope_range(images):
    slopes = []
    names = images["plant"].unique()
    for i in range(500):
        drawn = np.random.default_rng(i).choice(names, len(names))
        rows = [images[images["plant"] == name] for name in drawn]
        slopes.append(slope(pd.concat(rows)))
    return np.quantile(slopes, [0.05, 0.95])


def read_model(image):
    path = us.IMAGES / image.plant / f"{image.time:%Y-%m}" / image.file
    file = xr.open_dataset(path, group="PRODUCT")
    inputs = xr.open_dataset(path, group="PRODUCT/SUPPORT_DATA/INPUT_DATA")

    x, y = us.metres_from(us.SITES[image.plant], file["latitude"], file["longitude"])
    near = (np.hypot(x, y) < 30_000) & (file["qa_value"] >= 0.75)
    fields = [
        file["air_mass_factor_troposphere"],
        inputs["surface_altitude"],
        inputs["surface_albedo_nitrogendioxide_window"],
    ]
    medians = [field.where(near).median().item() for field in fields]
    file.close()
    inputs.close()
    return medians


def wind_check():
    images = hours.read(obiliq.OUT.name, "time")
    power = hours.read("kosovo_units.csv", "time").sum(axis=1, min_count=1)
    last_3_hours = power.rolling(3).mean()
    images["mw"] = last_3_hours.reindex(images.index.floor("h")).to_numpy()
    images = images[images["mw"] > 0].copy()

    nox = images["plants"].clip(lower=50) / images["seen"] / obiliq.us_shares().median()
    images["rate"] = nox / images["mw"]
    angle = (images["wind_from"] - obiliq.FROM_CITY + 180) % 360 - 180
    names = ["from the city", "sideways", "to the city"]
    images["wind"] = pd.cut(angle.abs(), [0, 45, 135, 181], right=False, labels=names)
    by_wind = images.groupby("wind", observed=True)

    tries = []
    for i in range(500):
        drawn = by_wind.sample(frac=1, replace=True, random_state=i)
        tries.append(drawn.groupby("wind", observed=True)["rate"].median())
    tries = pd.DataFrame(tries)

    table = pd.DataFrame()
    table["images"] = by_wind.size()
    table["kg_per_mwh"] = by_wind["rate"].median()
    table["low"] = tries.quantile(0.05)
    table["high"] = tries.quantile(0.95)
    table["city_kg_h"] = by_wind["city"].median()
    return table


def main():
    plants = pd.read_csv(height.OUT, parse_dates=["time"])
    low, high = slope_range(plants)
    print(f"slope in the US: {slope(plants):.2f} (1 means the correction has the right size)")
    print(f"90% range {low:.2f} to {high:.2f}")

    kosovo = pd.read_csv(obiliq.OUT, parse_dates=["time"])
    kosovo = kosovo[kosovo["time"].dt.year == 2021]
    images = pd.concat([plants, kosovo], ignore_index=True)
    images[["model", "height", "brightness"]] = [read_model(image) for image in images.itertuples()]
    images["plume"] = images["seen"] * images["model"]

    columns = ["seen", "plume", "model", "height", "brightness"]
    table = images.groupby("plant")[columns].median().sort_values("seen")
    print("\nplume is how well it sees the smoke, model is what it assumed for the whole air:")
    print(table.round(3).to_string())

    print("\nkg of NOx per MWh at Obiliq when the wind blows:")
    print(wind_check().round(2).to_string())


if __name__ == "__main__":
    main()
