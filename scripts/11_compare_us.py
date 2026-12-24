
import json
import re

import pandas as pd

from plume import config, io_campd

CAMPD = config.REPO_ROOT / "data" / "raw" / "campd"
PROCESSED = config.REPO_ROOT / "data" / "processed"


def slug(name):
    return re.sub(r"\W+", "_", name.lower())


def utc_offset(lon):
    if lon < -105:
        return 7
    if lon < -87:
        return 6
    return 5


def load_emissions(facility_id, lon):
    records = []

    for path in sorted(CAMPD.glob(f"{facility_id}_2021-*.json")):
        records.extend(json.loads(path.read_text()))

    data = io_campd.plant_hourly(records)

    local_time = (
        pd.to_datetime(data["date"])
        + pd.to_timedelta(data["hour"].astype(int), unit="h")
    )

    data.index = local_time + pd.Timedelta(hours=utc_offset(lon))

    return data["nox_kg_h"].sort_index().rolling(3).mean()


def match_plant(site):
    path = PROCESSED / f"physics_{slug(site['name'])}.csv"

    if not path.exists():
        return pd.DataFrame()

    data = pd.read_csv(path, parse_dates=["time"])
    data = data[data["result"] == "good"].copy()

    emissions = load_emissions(site["facility_id"], site["lon"])

    data["real_kg_h"] = emissions.reindex(
        data["time"].dt.floor("h")
    ).to_numpy()

    data["plant"] = slug(site["name"])
    data["role"] = site["role"]

    return data


def main():
    sites = [
        site
        for site in config.load_sites()
        if site["role"] in ("train", "cluster")
    ]

    data = pd.concat(
        [match_plant(site) for site in sites],
        ignore_index=True,
    )

    data = data.dropna(subset=["real_kg_h"])
    data.to_csv(PROCESSED / "us_matched.csv", index=False)

    summary = data.groupby("plant").agg(
        images=("time", "count"),
        physics=("nox_kg_h", "median"),
        real=("real_kg_h", "median"),
    )

    summary["percent"] = (
        100 * summary["physics"]
        / summary["real"].replace(0, float("nan"))
    )

    print(summary.round().to_string())

    running = data[data["real_kg_h"] > 100]

    ratio = (
        running["nox_kg_h"] / running["real_kg_h"]
    ).median()

    print(
        f"\n{len(data)} images, physics gets "
        f"{100 * ratio:.0f}% of the real number"
    )

    correlation = data["nox_kg_h"].corr(
        data["real_kg_h"],
        method="spearman",
    )

    print(
        f"do they go up and down together? "
        f"{correlation:.2f} (1 is perfect, 0 is not at all)"
    )


if __name__ == "__main__":
    main()
