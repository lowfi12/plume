from importlib import import_module

import numpy as np
import pandas as pd

train = import_module("30_train")

TONNES = {2020: 16_213, 2021: 14_768, 2025: 14_681}


def main():
    us = train.load_data()
    trees = train.fit_trees(us)

    obiliq = pd.read_csv(train.PROCESSED / "obiliq_split.csv", parse_dates=["time"])
    obiliq = obiliq.rename(columns={"plants": "split"}).assign(plant="obiliq")
    obiliq = train.add_features(obiliq)
    obiliq["trees"] = obiliq["physics"] * np.exp(trees.predict(obiliq[train.FEATURES]))
    obiliq.to_csv(train.PROCESSED / "obiliq_corrected.csv", index=False)

    quarters = obiliq.resample("QS", on="time")[["physics", "trees"]].median()
    years = quarters.groupby(quarters.index.year).mean()
    years["published"] = pd.Series(TONNES) * 1000 / (365 * 24)

    print(f"learned from {us['plant'].nunique()} US plants, corrected {len(obiliq)} images\n")
    print(years.round().to_string())


if __name__ == "__main__":
    main()
