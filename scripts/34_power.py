from importlib import import_module

import pandas as pd

compare = import_module("11_compare_us")
us = import_module("13_split_us")
train = import_module("30_train")


def hourly_power(hourly, site):
    rows = hourly[hourly["facility_id"] == site["facility_id"]]
    hour_utc = rows["hour"].astype(int) + compare.utc_offset(site["lon"])
    time = pd.to_datetime(rows["date"]) + pd.to_timedelta(hour_utc, unit="h")
    power = pd.Series(rows["gross_load_mw"].to_numpy(), index=time)
    return power.sort_index().rolling(3).mean()


def add_power(images):
    hourly = pd.read_parquet(train.PROCESSED / "campd_hourly_2021.parquet")
    for plant, rows in images.groupby("plant"):
        power = hourly_power(hourly, us.SITES[plant])
        hours = rows["time"].dt.floor("h")
        images.loc[rows.index, "mw"] = power.reindex(hours).to_numpy()
    return images[images["mw"] > 0].copy()


def main():
    images = pd.read_csv(train.PROCESSED / "us_predictions.csv", parse_dates=["time"])
    images = add_power(images)
    print(f"{len(images)} images with power")

    images["real"] = images["real_kg_h"] / images["mw"]
    images["satellite"] = images["trees"] / images["mw"]
    rates = images.groupby("plant")[["real", "satellite"]].median()

    error = pd.DataFrame()
    for plant, rows in images.groupby("plant"):
        other_plants = rates["real"].drop(plant)
        guesses = {
            "trees": rows["trees"],
            "one_amount": rows["trees"].median(),
            "usual_rate": other_plants.median() * rows["mw"],
            "satellite_rate": rates.loc[plant, "satellite"] * rows["mw"],
            "own_rate": rates.loc[plant, "real"] * rows["mw"],
        }
        for name, guess in guesses.items():
            percent = 100 * guess / rows["real_kg_h"]
            error.loc[plant, name] = (percent - 100).abs().median()

    error.loc["average"] = error.mean()
    print("\nerror of single images in %:")
    print(error.round(1).to_string())

    rates["percent"] = 100 * rates["satellite"] / rates["real"]
    print("\nkg of NOx per MWh:")
    print(rates.round(2).to_string())
    mistake = (rates["percent"] - 100).abs().median()
    print(f"\ntypical mistake in kg per MWh: {mistake:.0f}%")


if __name__ == "__main__":
    main()
