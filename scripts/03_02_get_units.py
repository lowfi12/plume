import pandas as pd
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

from plume import config

RAW = config.REPO_ROOT / "data" / "raw" / "entsoe"
PROCESSED = config.REPO_ROOT / "data" / "processed"
FIRST_MONTH = "2021-08-01"
UNITS = ["KS_TGA3", "KS_TGA4", "KS_TGA5", "KS_TGB1", "KS_TGB2"]


def get_month(client, start):
    end = start + pd.DateOffset(months=1)
    answer = client.query_generation_per_plant("XK", start=start, end=end)
    made = answer.xs("Actual Aggregated", axis=1, level=-1).droplevel(1, axis=1)
    return made.reindex(columns=UNITS).tz_convert("UTC").tz_localize(None).rename_axis("time")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    client = EntsoePandasClient(
        api_key=config.get_secret("ENTSOE_TOKEN"), timeout=60, retry_count=20, retry_delay=10
    )

    starts = pd.date_range(FIRST_MONTH, pd.Timestamp.now(), freq="MS", tz="UTC")[:-1]
    for start in starts:
        path = RAW / f"{start:%Y-%m}.csv"
        if path.exists():
            continue
        try:
            month = get_month(client, start)
        except NoMatchingDataError:
            print(f"{start:%Y-%m} nothing")
            continue
        month.to_csv(path)
        print(f"{start:%Y-%m} {len(month)} rows")

    months = [
        pd.read_csv(path, parse_dates=["time"], index_col="time") for path in RAW.glob("*.csv")
    ]
    units = pd.concat(months).resample("h").mean()
    units.to_csv(PROCESSED / "kosovo_units.csv")

    print(f"\n{units.index[0]} to {units.index[-1]} UTC, {len(units)} hours")
    print("hours without a number:")
    print(units.isna().sum().to_string())

    eurostat = pd.read_csv(PROCESSED / "kosovo_power.csv", parse_dates=["month"], index_col="month")
    entsoe = units.sum(axis=1).resample("MS").sum() / 1000
    print("\nGWh per month:")
    print(pd.DataFrame({"entsoe": entsoe, "eurostat": eurostat["gwh"]}).round().to_string())


if __name__ == "__main__":
    main()
