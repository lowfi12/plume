from importlib import import_module

import pandas as pd

check = import_module("32_check_power")

METHODS = check.METHODS
POWERS = ["eurostat", "whole_month", "same_hours"]


def read(file, time):
    return pd.read_csv(check.PROCESSED / file, parse_dates=[time], index_col=time)


def main():
    images = read("obiliq_corrected.csv", "time")
    power = read("kosovo_units.csv", "time").sum(axis=1, min_count=1)

    last_3_hours = power.rolling(3).mean()
    images["same_hours"] = last_3_hours.reindex(images.index.floor("h")).to_numpy()
    good = images[images["same_hours"].notna()]
    print(f"{len(good)} of {len(images)} images have power for their hour")

    by_month = good.resample("MS")
    months = by_month[METHODS + ["same_hours"]].median()[by_month.size() >= 5]
    months["whole_month"] = power.resample("MS").mean()
    months["eurostat"] = read("kosovo_power.csv", "month")["mw"]
    months = months.dropna()

    share = 100 * months["whole_month"] / months["eurostat"]
    print(f"{len(months)} months, entsoe has {share.min():.0f} to {share.max():.0f}% of eurostat")

    print("\nsingle images:")
    print(good[METHODS].corrwith(good["same_hours"], method="spearman").round(2).to_string())

    print("\nmonths:")
    print(months.corr(method="spearman").loc[METHODS, POWERS].round(2).to_string())

    changes = check.without_season(months)
    print("\nmonths without the season:")
    print(changes.corr(method="spearman").loc[METHODS, POWERS].round(2).to_string())

    gains = []
    for i in range(2000):
        drawn = changes.sample(frac=1, replace=True, random_state=i)
        scores = drawn.corr(method="spearman").loc["trees"]
        gains.append(scores["same_hours"] - scores["eurostat"])
    low, high = pd.Series(gains).quantile([0.05, 0.95])
    print(f"\ntrees, same_hours minus eurostat: 90% range {low:.2f} to {high:.2f}")


if __name__ == "__main__":
    main()
