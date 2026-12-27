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
    table["turned"] = ((table["plume_from"] - table["wind_from"] + 180) % 360 - 180).abs()

    print(f"{(table['split'] < 50).sum()} of {len(table)} images are under 50 kg/h, raised to 50")
    table["physics"] = table["split"].clip(lower=50)
    return table


def load_data():
    table = pd.read_csv(PROCESSED / "us_split.csv", parse_dates=["time"])
    missing = set(PLANTS) - set(table["plant"])
    if missing:
        raise SystemExit(f"no images of {sorted(missing)} in us_split.csv")

    running = table["plant"].isin(PLANTS) & (table["real_kg_h"] > 100)
    table = add_features(table[running]).dropna(subset=[*FEATURES, "physics"])
    print(f"{len(table)} images across {table['plant'].nunique()} plants")
    return table


def log_error(table):
    return np.log(table["real_kg_h"] / table["physics"])


def fit_trees(table):
    weights = 1 / table.groupby("plant")["plant"].transform("size")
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
    return trees.fit(table[FEATURES], log_error(table), sample_weight=weights / weights.mean())


def score(rows):
    scores = {}
    for method in METHODS:
        ratio = rows[method] / rows["real_kg_h"]
        error = (ratio - 1).abs()
        scores[method] = {
            "median_error_%": 100 * error.median(),
            "p90_error_%": 100 * error.quantile(0.9),
            "median_ratio_%": 100 * ratio.median(),
            "median_log_error": np.log(ratio).abs().median(),
            "spearman": rows[method].corr(rows["real_kg_h"], method="spearman"),
        }
    return pd.DataFrame(scores).T.rename_axis("method")


def report(rows, title):
    plants = rows.groupby("plant")[[*METHODS, "real_kg_h"]].apply(score)
    print(f"\n{title}\n\nAll images pooled:")
    print(score(rows).round(3).to_string())
    print("\nEqual-weight average across plants:")
    print(plants.groupby("method").mean().round(3).to_string())
    print("\nIndividual plants:")
    print(plants.round(3).to_string())


def main():
    table = load_data()

    done = []
    for plant, test in table.groupby("plant"):
        learn = table[table["plant"] != plant]
        one_number = log_error(learn).groupby(learn["plant"]).median().median()
        test = test.assign(
            one_number=test["physics"] * np.exp(one_number),
            trees=test["physics"] * np.exp(fit_trees(learn).predict(test[FEATURES])),
        )
        done.append(test)
    done = pd.concat(done)
    done.to_csv(PROCESSED / "us_predictions.csv", index=False)

    print("\nImages per plant:")
    print(done.groupby("plant").size().to_string())
    report(done, "Image-level performance")

    by_month = done.groupby(["plant", done["time"].dt.to_period("M").rename("month")])
    months = by_month[[*METHODS, "real_kg_h"]].median()
    months["images"] = by_month.size()
    print("\nMonthly sample sizes:")
    print(months.groupby("plant")["images"].agg(["count", "median", "min"]).to_string())
    report(months, "Monthly performance")

    print("\nWhat the trees look at most:")
    looks = pd.Series(fit_trees(table).feature_importances_, FEATURES)
    print(looks.sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
