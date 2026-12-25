import argparse
import re

import pandas as pd

from plume import config, overpass

RAW = config.REPO_ROOT / "data" / "raw"
OUT = config.REPO_ROOT / "data" / "processed"


def slug(name):
    """The folder name of a plant: Milton R. Young -> milton_r_young."""
    return re.sub(r"\W+", "_", name.lower())


def places(area):
    """Folder name, latitude and longitude of every plant in this area."""
    if area == "us":
        sites = [site for site in config.load_sites() if site["role"] in ("train", "cluster")]
        return [(slug(site["name"]), site["lat"], site["lon"]) for site in sites]
    return [("obiliq", 42.685, 21.07)]  # halfway between Kosova A and B


def run(name, lat, lon, wind_folder):
    """One row for every image of this plant."""
    rows = []
    for folder in sorted((RAW / "tropomi" / name).glob("20*")):
        if not (wind_folder / f"{folder.name}_surface.nc").exists():
            print(f"{name} {folder.name}: no wind file, skipped")
            continue
        for path in sorted(folder.glob("*.nc")):
            try:
                rows.append(overpass.estimate(path, lat, lon, wind_folder) | {"file": path.name})
            except OSError as error:
                print(f"{name} {folder.name}: can't open {path.name} ({error})")
        good = sum(row["result"] == "good" for row in rows)
        print(f"{name} {folder.name}: {good} good images so far, out of {len(rows)}")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("area", choices=["obiliq", "us"])
    area = parser.parse_args().area
    OUT.mkdir(parents=True, exist_ok=True)
    for name, lat, lon in places(area):
        table = run(name, lat, lon, RAW / "era5" / area)
        if table.empty:
            continue
        table.to_csv(OUT / f"physics_{name}.csv", index=False)
        print(table["result"].value_counts().to_string())
        good = table[table["result"] == "good"]
        print(good.groupby(good["time"].dt.year)["nox_kg_h"].agg(["count", "median"]).round())


if __name__ == "__main__":
    main()
