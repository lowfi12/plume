import pandas as pd

from plume import config

PROCESSED = config.REPO_ROOT / "data" / "processed"
METHODS = ["nox_kg_h", "split", "trees", "city"]


def without_season(table):
    return table - table.groupby(table.index.month).transform("median")


def follows_power(table):
    return table[METHODS].corrwith(table["mw"], method="spearman")


def main():
    images = pd.read_csv(PROCESSED / "obiliq_corrected.csv", parse_dates=["time"])
    by_month = images.resample("MS", on="time")
    months = by_month[METHODS].median()[by_month.size() >= 5]

    power = pd.read_csv(PROCESSED / "kosovo_power.csv", parse_dates=["month"], index_col="month")
    both = months.join(power["mw"], how="inner")

    print(f"{len(both)} months with at least 5 images and a power number\n")
    result = pd.DataFrame(
        {
            "follows": follows_power(both),
            "without_season": follows_power(without_season(both)),
        }
    )
    print(result.round(2).to_string())

    print("\nthe 10 months with the least power, and their place by satellite (1 is the lowest):")
    both["satellite_place"] = both["trees"].rank()
    print(both.nsmallest(10, "mw")[["mw", "trees", "satellite_place"]].round().to_string())


if __name__ == "__main__":
    main()
