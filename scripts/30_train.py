import lightgbm as lgb
import numpy as np
import pandas as pd

from plume import config

PROCESSED = config.REPO_ROOT / "data" / "processed"

PLANTS = [
    "intermountain",
    "thomas_hill",
    "new_madrid",
    "labadie",
    "miami_fort",
    "colstrip",
    "craig",
    "jim_bridger",
    "laramie_river",
    "dave_johnston",
    "gerald_gentleman",
    "cumberland",
    "nebraska_city",
    "jeffrey",
    "cayuga",
]
FEATURES = ["season", "wind_m_s", "pixels", "cuts", "turned"]
METHODS = ["physics", "one_number", "trees"]


def add_features(table):
    table = table.copy()
    days = np.where(table["time"].dt.is_leap_year, 366, 365)
    table["season"] = -np.cos(2 * np.pi * (table["time"].dt.day_of_year - 15) / days)
    turn = (table["plume_from"] - table["wind_from"] + 180) % 360 - 180
    table["turned"] = turn.abs()

    low = (table["split"] < 50).sum()
    print(f"{low} of {len(table)} images are under 50 kg/h, raised to 50")
    table["physics"] = table["split"].clip(lower=50)
    return table


def load_data():
    table = pd.read_csv(PROCESSED / "us_split.csv", parse_dates=["time"])
    missing = set(PLANTS) - set(table["plant"])
    if missing:
        raise SystemExit(f"no images of {sorted(missing)} in us_split.csv")

    table = table[table["plant"].isin(PLANTS)]
    table = table[table["real_kg_h"] > 100]
    table = add_features(table)
    table = table.dropna(subset=FEATURES + ["physics"])
    print(f"{len(table)} images across {table['plant'].nunique()} plants")
    return table


def log_error(table):
    return np.log(table["real_kg_h"] / table["physics"])


def fit_trees(table):
    images = table.groupby("plant")["plant"].transform("size")
    weights = 1 / images
    trees = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=6,
        max_depth=3,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        random_state=0,
        verbosity=-1,
    )
    trees.fit(table[FEATURES], log_error(table), sample_weight=weights / weights.mean())
    return trees


def predict_unseen(table):
    predicted = []
    for plant, test in table.groupby("plant"):
        learn = table[table["plant"] != plant]
        test = test.copy()

        usual_error = log_error(learn).groupby(learn["plant"]).median().median()
        test["one_number"] = test["physics"] * np.exp(usual_error)

        trees = fit_trees(learn)
        test["trees"] = test["physics"] * np.exp(trees.predict(test[FEATURES]))
        predicted.append(test)
    return pd.concat(predicted)


def report(rows, title):
    error = pd.DataFrame()
    follows = pd.DataFrame()
    for plant, images in rows.groupby("plant"):
        real = images["real_kg_h"]
        for method in METHODS:
            percent = 100 * images[method] / real
            error.loc[plant, method] = (percent - 100).abs().median()
            follows.loc[plant, method] = images[method].corr(real, method="spearman")
    error.loc["average"] = error.mean()
    follows.loc["average"] = follows.mean()

    print(f"\n{title}, error in %:")
    print(error.round(1).to_string())
    print(f"\n{title}, how well they follow the real number:")
    print(follows.round(2).to_string())


def main():
    table = load_data()
    print(table["plant"].value_counts().to_string())

    predicted = predict_unseen(table)
    predicted.to_csv(PROCESSED / "us_predictions.csv", index=False)
    report(predicted, "single images")

    month = predicted["time"].dt.month.rename("month")
    months = predicted.groupby(["plant", month])[METHODS + ["real_kg_h"]].median()
    report(months, "months")

    trees = fit_trees(table)
    looks = pd.Series(trees.feature_importances_, FEATURES)
    print("\nwhat the trees look at most:")
    print(looks.sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
