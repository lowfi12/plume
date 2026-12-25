import numpy as np
import pandas as pd
import pytest
import xarray as xr

from plume import overpass, units
from plume.synthetic import Source, make_scene

TIME = pd.Timestamp("2021-07-01 11:20")
LAT, LON = 42.685, 21.07


def save_wind(folder, *hours):
    hours = pd.to_datetime(list(hours))
    wind = xr.Dataset({"u10": ("valid_time", np.ones(len(hours)))}, {"valid_time": hours})
    wind.to_netcdf(folder / "2021-07_surface.nc")


@pytest.fixture
def image(monkeypatch):
    scene = make_scene([Source(0, 0, 10.0)], 5.0, 270, tau_s=2.5 * 3600)
    seconds = np.hypot(scene.x, scene.y) / 5.0
    no2 = scene.no2 / (1.6 * np.exp(-seconds / 1638) + 1.31) + 3e-5
    lat = LAT + scene.y.ravel() / 111_320
    lon = LON + scene.x.ravel() / (111_320 * np.cos(np.deg2rad(LAT)))
    corners = np.repeat(lat[:, None], 4, axis=1), np.repeat(lon[:, None], 4, axis=1)
    monkeypatch.setattr(overpass.io_tropomi, "read", lambda path: (*corners, no2.ravel()))
    monkeypatch.setattr(overpass.io_era5, "overpass_time", lambda path: TIME)
    monkeypatch.setattr(overpass, "wind_at", lambda *args: (5.0, 270))


def test_estimate_finds_the_nox(image, tmp_path):
    save_wind(tmp_path, "2021-07-01 11:00", "2021-07-01 12:00")
    row = overpass.estimate("image.nc", LAT, LON, tmp_path)
    assert row["result"] == "good"
    real = units.kg_per_s_to_kg_per_h(units.no2_mol_to_kg(10.0))
    assert row["nox_kg_h"] == pytest.approx(real, rel=0.1)


def test_wind_of_another_day_is_not_used(image, tmp_path):
    save_wind(tmp_path, "2021-06-30 11:00", "2021-07-02 11:00")
    assert overpass.estimate("image.nc", LAT, LON, tmp_path)["result"] == "no wind"
