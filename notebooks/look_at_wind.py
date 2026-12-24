import ddeq

from plume import config, io_era5

RAW = config.REPO_ROOT / "data" / "raw"
DAYS = [
    "2021-01-01",
    "2021-01-21",
    "2021-02-22",
    "2021-02-28",
    "2021-05-09",
    "2021-07-11",
    "2021-09-07",
    "2021-10-25",
]
for day in DAYS:
    month = day[:7]
    paths = (RAW / "tropomi" / "obiliq" / month).glob("*.nc*")
    times = [io_era5.overpass_time(path) for path in paths]
    times = sorted(time for time in times if time is not None and str(time.date()) == day)
    wind = ddeq.era5.read(
        sng_filename=RAW / "era5" / "obiliq" / f"{month}_surface.nc",
        lvl_filename=RAW / "era5" / "obiliq" / f"{month}_pressure.nc",
        method="GNFR-A",
        times=times,
    ).sel(lat=42.75, lon=21.0)
    for time, speed, came_from in zip(times, wind.speed.values, wind.direction.values):
        goes_to = (came_from + 180) % 360
        print(f"{time:%d %b %H:%M}  {speed:4.1f} m/s, blowing towards {goes_to:3.0f} degrees")
