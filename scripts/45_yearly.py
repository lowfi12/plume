from importlib import import_module

import pandas as pd

rate = import_module("34_power")
height = import_module("38_plume_height")


def load_images():
    images = rate.add_power(pd.read_csv(height.OUT, parse_dates=["time"]))
    images["satellite"] = images["physics"] / images["seen"] / images["mw"]
    images["real"] = images["real_kg_h"] / images["mw"]
    return images


def correct(images, share):
    usual = pd.Series({plant: share.drop(plant).median() for plant in share.index})
    return 100 * images.groupby("plant")["satellite"].median() / usual


def monthly_tonnes(kg_per_mwh):
    hourly = pd.read_parquet(height.train.PROCESSED / "campd_hourly_2021.parquet")
    names = {height.us.SITES[plant]["facility_id"]: plant for plant in kg_per_mwh.index}
    hourly["plant"] = hourly["facility_id"].map(names)
    hourly["month"] = hourly["date"].str[:7]
    hourly["real_tonnes"] = hourly["nox_kg_h"] / 1000
    hourly["guess_tonnes"] = hourly["gross_load_mw"] * hourly["plant"].map(kg_per_mwh) / 1000
    return hourly.groupby(["plant", "month"])[["real_tonnes", "guess_tonnes"]].sum()


def percent_off(tonnes):
    return 100 * tonnes["guess_tonnes"] / tonnes["real_tonnes"] - 100


def main():
    images = load_images()
    share, image_error = height.score(images, "satellite")
    months = monthly_tonnes(correct(images, share))

    years = months.groupby("plant").sum()
    years["images_%"] = image_error
    years["months_%"] = percent_off(months).abs().groupby("plant").median()
    years["year_%"] = percent_off(years)
    print("2021, every plant measured without its own real numbers:")
    print(years.sort_values("year_%").round(1).to_string())

    errors = years[["images_%", "months_%", "year_%"]].abs()
    print("\nerror in %:")
    print(errors.agg(["mean", "median"]).round(1).to_string())
    print(f"\nall plants together: {percent_off(years.sum()):+.1f}%")


if __name__ == "__main__":
    main()
