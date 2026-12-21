import netCDF4
import numpy as np
import pandas as pd
import pytest

from plume import io_era5


def test_overpass_time_is_the_middle_scanline(tmp_path):
    path = tmp_path / "fake.nc4"
    with netCDF4.Dataset(path, "w") as nc:
        product = nc.createGroup("PRODUCT")
        product.createDimension("time", 1)
        product.createDimension("scanline", 3)
        variable = product.createVariable("time_utc", str, ("time", "scanline"))
        variable[0, :] = np.array(
            [
                "2021-07-01T11:20:01.000000Z",
                "2021-07-01T11:20:02.000000Z",
                "2021-07-01T11:20:03.000000Z",
            ],
            dtype=object,
        )
    assert io_era5.overpass_time(path) == pd.Timestamp("2021-07-01 11:20:02")


def test_hours_on_both_sides_without_repeats():
    times = [pd.Timestamp("2021-07-01 10:20"), pd.Timestamp("2021-07-01 11:59")]
    hours = io_era5.hours_around(times)
    assert [hour.hour for hour in hours] == [10, 11, 12]


def test_area_is_on_the_grid():
    assert io_era5.area_around(42.68, 21.07) == [43.75, 20.0, 41.75, 22.0]


def test_request_has_the_days_and_hours():
    hours = [pd.Timestamp("2021-07-01 11:00"), pd.Timestamp("2021-07-03 12:00")]
    request = io_era5.era5_request(hours, [43.75, 20.0, 41.75, 22.0], ["geopotential"], [850])
    assert request["month"] == ["07"]
    assert request["day"] == ["01", "03"]
    assert request["time"] == ["11:00", "12:00"]
    assert request["pressure_level"] == ["850"]


def test_request_refuses_two_months():
    hours = [pd.Timestamp("2021-07-31 11:00"), pd.Timestamp("2021-08-01 11:00")]
    with pytest.raises(ValueError, match="one month"):
        io_era5.era5_request(hours, [43.75, 20.0, 41.75, 22.0], ["geopotential"])
