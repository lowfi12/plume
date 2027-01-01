from importlib import import_module

import pandas as pd

check = import_module("32_check_power")
hours = import_module("33_check_hours")
rate = import_module("34_power")
height = import_module("38_plume_height")

OUT = check.PROCESSED / "obiliq_seen.csv"
OFFICIAL_TONNES_2025 = 14_681
FROM_CITY = 107

height.us.SITES["obiliq"] = {"lat": 42.685, "lon": 21.07}


def us_shares():
    images = rate.add_power(pd.read_csv(height.OUT, parse_dates=["time"]))
    images["satellite"] = images["physics"] / images["seen"] / images["mw"]
    images["real"] = images["real_kg_h"] / images["mw"]
    plants = images.groupby("plant")[["satellite", "real"]].median()
    return plants["satellite"] / plants["real"]


def load_images():
    if not OUT.exists():
        images = pd.read_csv(check.PROCESSED / "obiliq_split.csv", parse_dates=["time"])
        images["plant"] = "obiliq"
        images["seen"] = [height.seen_share(image) for image in images.itertuples()]
        images.to_csv(OUT, index=False)

    images = hours.read(OUT.name, "time")
    angle = (images["wind_from"] - FROM_CITY + 180) % 360 - 180
    return images[angle.abs() >= 45].copy()


def main():
    images = load_images()
    print(f"the satellite sees {images['seen'].median():.2f} of the smoke at Obiliq")

    power = hours.read("kosovo_units.csv", "time").sum(axis=1, min_count=1)
    last_3_hours = power.rolling(3).mean()
    images["mw"] = last_3_hours.reindex(images.index.floor("h")).to_numpy()
    images = images[images["mw"] > 0].copy()
    images["split"] = images["plants"].clip(lower=50)
    images["nox"] = images["split"] / images["seen"]
    images["rate"] = images["nox"] / images["mw"]

    by_month = images.resample("MS")
    months = by_month[["split", "nox", "mw"]].median()
    changes = check.without_season(months[by_month.size() >= 5])
    print(f"\nhow well {len(changes)} months follow the power, without the season:")
    follows = changes[["split", "nox"]].corrwith(changes["mw"], method="spearman")
    print(follows.round(2).to_string())

    shares = us_shares()
    by_year = images.groupby(images.index.year)
    years = pd.DataFrame()
    years["images"] = by_year.size()
    years["kg_per_mwh"] = by_year["rate"].median() / shares.median()
    years["gwh"] = power.groupby(power.index.year).sum() / 1000
    satellite = by_year["rate"].median() * years["gwh"]
    years["tonnes"] = satellite / shares.median()
    years["low"] = satellite / shares.quantile(0.9)
    years["high"] = satellite / shares.quantile(0.1)
    print("\nfull years, low and high from how wrong the US plants were:")
    print(years.loc[2022:2025].round(2).to_string())

    official = OFFICIAL_TONNES_2025 / years.loc[2025, "gwh"]
    print(f"\nofficial for 2025: {official:.2f} kg per MWh, {OFFICIAL_TONNES_2025} tonnes")


if __name__ == "__main__":
    main()
