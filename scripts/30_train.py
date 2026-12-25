import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

from plume import config

PROCESSED = config.REPO_ROOT / "data" / "processed"

PLANTS = [
    "intermountain",
    "thomas_hill",
    "new_madrid",
    "labadie",
    "miami_fort",
    "colstrip",
]

FEATURES = ["season", "wind_m_s", "pixels", "cuts", "turned"]
METHODS = ["physics", "one_number", "trees"]

REQUIRED = [
    "plant",
    "time",
    "real_kg_h",
    "split",
    "wind_m_s",
    "pixels",
    "cuts",
    "plume_from",
    "wind_from",
]


def load_data():
    table = pd.read_csv(PROCESSED / "us_split.csv")

    missing = set(REQUIRED) - set(table.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    table["time"] = pd.to_datetime(table["time"], errors="coerce")

    numeric = [column for column in REQUIRED if column not in ("plant", "time")]
    table[numeric] = table[numeric].apply(pd.to_numeric, errors="coerce")

    valid = (
        table["plant"].isin(PLANTS)
        & table["time"].notna()
        & (table["real_kg_h"] > 100)
        & np.isfinite(table["real_kg_h"])
        & np.isfinite(table["split"])
    )

    table = table.loc[valid].copy()

    table = add_features(table)

    valid_features = np.isfinite(table[FEATURES].to_numpy(dtype=float)).all(axis=1)

    table = table.loc[valid_features].copy()

    missing_plants = set(PLANTS) - set(table["plant"].unique())
    if missing_plants:
        raise ValueError(f"No usable observations for: {sorted(missing_plants)}")

    return table


def add_features(table):
    table = table.copy()

    days = np.where(table["time"].dt.is_leap_year, 366, 365)

    table["season"] = -np.cos(2 * np.pi * (table["time"].dt.day_of_year - 15) / days)

    angle = (table["plume_from"] - table["wind_from"] + 180) % 360 - 180

    table["turned"] = angle.abs()
    table["physics"] = table["split"].clip(lower=50)

    return table


def new_trees():
    return lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=6,
        max_depth=3,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        random_state=0,
        n_jobs=-1,
        verbosity=-1,
    )


def exam(learn, test):
    error = np.log(learn["real_kg_h"] / learn["physics"])

    sizes = learn.groupby("plant")["plant"].transform("size")
    weights = 1.0 / sizes
    weights /= weights.mean()

    trees = new_trees().fit(
        learn[FEATURES],
        error,
        sample_weight=weights,
    )

    correction = learn.assign(error=error).groupby("plant")["error"].median().median()

    return test.assign(
        held_out=test["plant"].iloc[0],
        one_number=test["physics"] * np.exp(correction),
        trees=test["physics"] * np.exp(trees.predict(test[FEATURES])),
    )


def cross_validate(table):
    splitter = LeaveOneGroupOut()
    predictions = []

    for train_idx, test_idx in splitter.split(
        table[FEATURES],
        groups=table["plant"],
    ):
        learn = table.iloc[train_idx]
        test = table.iloc[test_idx].copy()

        predictions.append(exam(learn, test))

    return pd.concat(predictions, ignore_index=True)


def score(rows, column):
    ratio = rows[column] / rows["real_kg_h"]
    log_error = np.log(ratio)
    absolute_error = (ratio - 1).abs()

    return {
        "median_error_%": 100 * absolute_error.median(),
        "p90_error_%": 100 * absolute_error.quantile(0.9),
        "median_ratio_%": 100 * ratio.median(),
        "median_log_error": np.abs(log_error).median(),
        "spearman": rows[column].corr(
            rows["real_kg_h"],
            method="spearman",
        ),
    }


def score_table(rows):
    return pd.DataFrame.from_dict(
        {method: score(rows, method) for method in METHODS},
        orient="index",
    ).rename_axis("method")


def report(rows, title):
    plant_scores = pd.concat(
        {plant: score_table(group) for plant, group in rows.groupby("plant")},
        names=["plant", "method"],
    )

    print(title)
    print("\nAll images pooled:")
    print(score_table(rows).round(3))

    print("\nEqual-weight average across plants:")
    print(plant_scores.groupby(level="method").mean().round(3))

    print("\nIndividual plants:")
    print(plant_scores.round(3))


def main():
    pd.set_option("display.max_columns", None, "display.width", 120)

    table = load_data()

    done = cross_validate(table)

    done.to_csv(
        PROCESSED / "us_predictions.csv",
        index=False,
    )

    print(f"{len(done)} images across {done['plant'].nunique()} plants")

    print("\nImages per plant:")
    print(done.groupby("plant").size().to_string())

    report(done, "Image-level performance")

    monthly_groups = done.assign(month=done["time"].dt.to_period("M")).groupby(["plant", "month"])

    monthly = monthly_groups[[*METHODS, "real_kg_h"]].median()
    monthly["images"] = monthly_groups.size()
    monthly = monthly.reset_index()

    print("\nMonthly sample sizes:")
    print(monthly.groupby("plant")["images"].agg(["count", "median", "min"]).to_string())

    report(monthly, "\nMonthly performance")

    trees = new_trees().fit(table[FEATURES], np.log(table["real_kg_h"] / table["physics"]))
    print("\nWhat the trees look at most:")
    print(pd.Series(trees.feature_importances_, FEATURES).sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
