import numpy as np
import pandas as pd

from plume import config, io_tropomi, two_plumes, units
from plume.overpass import METRES

IMAGES = config.REPO_ROOT / "data" / "raw" / "tropomi" / "obiliq"
PROCESSED = config.REPO_ROOT / "data" / "processed"

LAT, LON = 42.685, 21.07
COLUMNS = ["nox_kg_h", "plants", "city"]


def split_image(image):
    lat, lon, no2 = io_tropomi.read(IMAGES / f"{image.time:%Y-%m}" / image.file)
    x = (lon.mean(axis=1) - LON) * METRES * np.cos(np.deg2rad(LAT))
    y = (lat.mean(axis=1) - LAT) * METRES
    return two_plumes.split(x, y, no2, image.wind_m_s, image.wind_from)


def main():
    table = pd.read_csv(PROCESSED / "physics_obiliq.csv", parse_dates=["time"])
    table = table[table["result"] == "good"].copy()

    mol_s = np.array([split_image(image) for image in table.itertuples()])
    table[["plants", "city"]] = units.kg_per_s_to_kg_per_h(units.no2_mol_to_kg(mol_s))
    table.to_csv(PROCESSED / "obiliq_split.csv", index=False)

    quarters = table.resample("QS", on="time")[COLUMNS].median()
    print("every year:")
    print(quarters.groupby(quarters.index.year).mean().round().to_string())

    spring = table[table["time"].dt.month.isin([4, 5])]
    by_year = spring.groupby(spring["time"].dt.year)
    medians = by_year[COLUMNS].median().round()
    medians["images"] = by_year.size()
    print("\nonly April and May:")
    print(medians.to_string())


if __name__ == "__main__":
    main()
