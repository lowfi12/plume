from importlib import import_module
from itertools import product

import numpy as np
import pandas as pd

hours = import_module("33_check_hours")
obiliq = import_module("39_obiliq")

KOSOVA_A = ["KS_TGA3", "KS_TGA4", "KS_TGA5"]
KOSOVA_B = ["KS_TGB1", "KS_TGB2"]


def us_mistake():
    images = hours.read("us_seen.csv", "time")
    images = images[images["real_kg_h"] > 100]
    share = np.log(images["physics"] / images["seen"] / images["real_kg_h"])

    plants = share.groupby(images["plant"]).median()
    rest = share - images["plant"].map(plants)
    by_month = rest.groupby([images["plant"], images.index.month]).median()
    season = by_month.groupby("time").median()
    return np.exp(plants.median()), np.exp(season)


def load_images():
    images = obiliq.load_images()
    units = hours.read("kosovo_units.csv", "time").dropna()
    power = pd.DataFrame()
    power["a"] = units[KOSOVA_A].sum(axis=1)
    power["b"] = units[KOSOVA_B].sum(axis=1)

    last_3_hours = power.rolling(3).mean()
    images[["a", "b"]] = last_3_hours.reindex(images.index.floor("h")).to_numpy()
    return images[images["a"] + images["b"] > 0].copy()


def fit(images, nox, extras):
    steps = np.arange(0, 8.01, 0.2)
    guesses = pd.DataFrame(product(steps, steps, extras), columns=["A", "B", "extra"])
    power = np.column_stack([images["a"], images["b"], np.ones(len(images))])
    guessed_nox = pd.DataFrame(power @ guesses.T.to_numpy(), index=images.index).clip(lower=1)
    wrong = np.log(guessed_nox).sub(np.log(nox), axis=0).abs()
    months = wrong.groupby(images.index.strftime("%Y-%m")).sum()

    count = len(months)
    draws = np.random.default_rng(0).multinomial(count, np.full(count, 1 / count), 500)
    tries = (draws @ months.to_numpy()).argmin(axis=1)

    guesses["A-B"] = guesses["A"] - guesses["B"]
    best = guesses.loc[months.sum().idxmin()]
    low = guesses.loc[tries].quantile(0.05)
    high = guesses.loc[tries].quantile(0.95)
    return {name: f"{best[name]:.1f} ({low[name]:.1f} to {high[name]:.1f})" for name in guesses}


def main():
    usual, season = us_mistake()
    images = load_images()
    print(f"{len(images)} images, kg of NOx per MWh, extra in kg/h\n")
    print("how much too high each month is in the US:")
    print(season.round(2).to_string())

    nox = images["plants"].clip(lower=50) / images["seen"] / usual
    nox_season = nox / images.index.month.map(season)
    rows = {
        "plain": fit(images, nox, [0]),
        "season": fit(images, nox_season, [0]),
        "season and extra": fit(images, nox_season, range(0, 601, 50)),
    }
    print("\n" + pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
