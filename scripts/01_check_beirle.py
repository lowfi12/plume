import pandas as pd

from plume import io_beirle, units
from plume.config import REPO_ROOT

RAW = REPO_ROOT / "data" / "raw" / "beirle"
OUT = REPO_ROOT / "data" / "processed" / "beirle_obiliq.csv"

LAT_MIN, LAT_MAX = 42.6, 42.75
LON_MIN, LON_MAX = 21.0, 21.15
# ^ the above is the bounded box around Kosova A and B + Prishtina


def main():
    files = sorted(RAW.glob("catalog_v2.0_*.csv"))
    if not files:
        raise SystemExit(f"No catalog files in {RAW}. Download them first (see README).")

    found = []
    for path in files:
        period = path.stem.removeprefix("catalog_v2.0_")
        catalog = io_beirle.read_catalog(path)
        inside = io_beirle.sources_in_box(catalog, LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)
        found.append(inside.assign(period=period))

    result = pd.concat(found)
    if result.empty:
        print("Nothing from the catalog inside the Obiliq box.")
        return

    result["t_per_year"] = units.kg_per_s_to_tonnes_per_year(result["E"])
    result["err_t_per_year"] = units.kg_per_s_to_tonnes_per_year(result["err"])
    print(result.to_string(index=False))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT, index=False)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
