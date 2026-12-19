import pytest

from plume import io_campd, units


def test_month_ranges_knows_leap_years():
    assert len(io_campd.month_ranges(2021)) == 12
    assert io_campd.month_ranges(2021)[1] == (2, "2021-02-01", "2021-02-28")
    assert io_campd.month_ranges(2024)[1] == (2, "2024-02-01", "2024-02-29")


RECORDS = [
    {
        "facilityId": 2103,
        "unitId": "1",
        "date": "2021-07-01",
        "hour": 0,
        "opTime": 1,
        "grossLoad": 430,
        "noxMass": 319.2,
    },
    {
        "facilityId": 2103,
        "unitId": "2",
        "date": "2021-07-01",
        "hour": 0,
        "opTime": 0,
        "grossLoad": None,
        "noxMass": None,
    },
    {
        "facilityId": 2103,
        "unitId": "1",
        "date": "2021-07-01",
        "hour": 1,
        "opTime": 1,
        "grossLoad": 320,
        "noxMass": 218.5,
    },
    {
        "facilityId": 2103,
        "unitId": "2",
        "date": "2021-07-01",
        "hour": 1,
        "opTime": 0.5,
        "grossLoad": 100,
        "noxMass": 80.0,
    },
]


def test_plant_hourly_adds_units_and_converts_to_kg():
    plant = io_campd.plant_hourly(RECORDS)
    assert len(plant) == 2
    assert plant["nox_kg_h"].iloc[0] == pytest.approx(units.lb_to_kg(319.2))
    assert plant["nox_kg_h"].iloc[1] == pytest.approx(units.lb_to_kg(218.5 + 80.0))
    assert list(plant["units_running"]) == [1, 2]
