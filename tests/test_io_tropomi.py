import math
from datetime import datetime

import pytest

from plume import io_tropomi


def test_box_is_160_km_each_way():
    west, south, east, north = io_tropomi.box_around(42.685, 21.071)
    km_per_deg_lon = 111.32 * math.cos(math.radians(42.685))
    assert (north - south) * 111.32 == pytest.approx(160)
    assert (east - west) * km_per_deg_lon == pytest.approx(160)


def test_months_cross_the_new_year():
    months = io_tropomi.months_between(datetime(2019, 11, 20), datetime(2020, 2, 3))
    assert months == [(2019, 11), (2019, 12), (2020, 1), (2020, 2)]


def test_december_ends_on_new_years_day():
    request = io_tropomi.month_request((20, 41, 22, 43), 2021, 12)
    assert request.temporal["stop"] == datetime(2022, 1, 1)


def test_nothing_before_the_small_pixels():
    request = io_tropomi.month_request((20, 41, 22, 43), 2019, 8)
    assert request.temporal["start"] == datetime(2019, 8, 6)
