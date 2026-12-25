import re

import numpy as np
import pandas as pd

from plume import config, io_tropomi, two_plumes, units
from plume.overpass import METRES
from plume.synthetic import Source

IMAGES = config.REPO_ROOT / "data" / "raw" / "tropomi"
PROCESSED = config.REPO_ROOT / "data" / "processed"

NEIGHBOUR_M = 60_000


def slug(name):
    return re.sub(r"\W+", "_", name.lower())


SITES = {slug(site["name"]): site for site in config.load_sites() if "facility_id" in site}


def metres_from(site, lat, lon):
    x = (lon - site["lon"]) * METRES * np.cos(np.deg2rad(site["lat"]))
    y = (lat - site["lat"]) * METRES
    return x, y


def neighbours(site):
    found = []
    for other in SITES.values():
        x, y = metres_from(site, other["lat"], other["lon"])
        if 0 < np.hypot(x, y) < NEIGHBOUR_M:
            found.append(Source(x_m=x, y_m=y, Q=1))
    return found


def split_image(image):
    site = SITES[image.plant]
    path = IMAGES / image.plant / f"{image.time:%Y-%m}" / image.file
    lat, lon, no2 = io_tropomi.read(path)
    x, y = metres_from(site, lat.mean(axis=1), lon.mean(axis=1))

    plants = [Source(x_m=0, y_m=0, Q=1), *neighbours(site)]
    places = [(plant, two_plumes.PLANTS_WIDTH_M) for plant in plants]
    return two_plumes.split(x, y, no2, image.wind_m_s, image.wind_from, places)[0]


def compare(plant, rows):
    row = {"plant": plant, "neighbours": bool(neighbours(SITES[plant])), "images": len(rows)}
    for name, column in [("cuts", "nox_kg_h"), ("split", "split")]:
        percent = 100 * rows[column] / rows["real_kg_h"]
        row[f"{name}_%"] = percent.median()
        row[f"{name}_error"] = (percent - 100).abs().median()
        row[f"{name}_follows"] = rows[column].corr(rows["real_kg_h"], method="spearman")
    return row


def main():
    table = pd.read_csv(PROCESSED / "us_matched.csv", parse_dates=["time"])
    mol_s = np.array([split_image(image) for image in table.itertuples()])
    table["split"] = units.kg_per_s_to_kg_per_h(units.no2_mol_to_kg(mol_s))
    table.to_csv(PROCESSED / "us_split.csv", index=False)

    running = table[table["real_kg_h"] > 100]
    result = pd.DataFrame([compare(plant, rows) for plant, rows in running.groupby("plant")])
    result = result.set_index("plant").sort_values("neighbours")
    print(result.round(2).to_string())
    print("\naverage:")
    print(result.groupby("neighbours").mean().round(2).to_string())


if __name__ == "__main__":
    main()
