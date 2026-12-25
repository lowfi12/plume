import pandas as pd
import requests

from plume import config

URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nrg_cb_pem"
COAL_IN_KOSOVO = {"geo": "XK", "siec": "C0000", "unit": "GWH", "sinceTimePeriod": "2019-08"}
RAW = config.REPO_ROOT / "data" / "raw" / "eurostat"
PROCESSED = config.REPO_ROOT / "data" / "processed"


def main():
    response = requests.get(URL, params={"format": "JSON", **COAL_IN_KOSOVO}, timeout=60)
    response.raise_for_status()
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (RAW / "kosovo_coal_power.json").write_text(response.text)

    answer = response.json()
    positions = answer["dimension"]["time"]["category"]["index"]
    gwh = {month: answer["value"].get(str(position)) for month, position in positions.items()}

    table = pd.DataFrame({"gwh": gwh}).dropna().astype(float)
    table.index = pd.to_datetime(table.index)
    table["mw"] = 1000 * table["gwh"] / (24 * table.index.days_in_month)
    table.rename_axis("month").to_csv(PROCESSED / "kosovo_power.csv")

    print(f"{len(table)} months, from {table.index[0]:%Y-%m} to {table.index[-1]:%Y-%m}")


if __name__ == "__main__":
    main()
