"""We get a NOx estimate for every satellite image"""

import ddeq
import numpy as np
import pandas as pd
import xarray as xr

from plume import io_era5, io_tropomi, physics, units
from plume.synthetic import Scene

LIFETIME_S = 2.5 * 3600
METRES = 111_320  # in one degree of latitude


def has_wind(time, wind_folder):
    with xr.open_dataset(wind_folder / f"{time:%Y-%m}_surface.nc") as file:
        hours = file["valid_time"].to_index()
    return abs(hours - time).min() < pd.Timedelta(minutes=31)


def wind_at(time, lat, lon, wind_folder):
    """This is the direction and the speed of the wind at the time of the image at the location of the plant"""
    wind = ddeq.era5.read(
        sng_filename=wind_folder / f"{time:%Y-%m}_surface.nc",
        lvl_filename=wind_folder / f"{time:%Y-%m}_pressure.nc",
        method="GNFR-A",
        times=[time],
        extent={"north": lat + 0.5, "south": lat - 0.5, "west": lon - 0.5, "east": lon + 0.5},
    ).sel(lat=lat, lon=lon, method="nearest")
    return wind.speed.item(), wind.direction.item()


def nox_per_no2(seconds):
    """This is the total NOX for each NO2 after x long in the air"""
    return 1.6 * np.exp(-seconds / 1638) + 1.31


def estimate(path, lat, lon, wind_folder):
    pixel_lat, pixel_lon, no2 = io_tropomi.read(path)
    x = (pixel_lon.mean(axis=1) - lon) * METRES * np.cos(np.deg2rad(lat))
    y = (pixel_lat.mean(axis=1) - lat) * METRES
    row = {"time": io_era5.overpass_time(path), "pixels": int((np.hypot(x, y) < 30_000).sum())}
    if row["pixels"] < 40:
        return row | {"result": "too cloudy"}
    if not has_wind(row["time"], wind_folder):
        return row | {"result": "no wind"}

    speed, came_from = wind_at(row["time"], lat, lon, wind_folder)
    row |= {"wind_m_s": speed, "wind_from": came_from}
    if speed < 2:
        return row | {"result": "weak wind"}

    scene = physics.turned_to_plume(
        Scene(
            x=x,
            y=y,
            no2=no2,
            no2_std=None,
            sources=[],
            u=speed,
            wind_from_degree=came_from,
            tau_s=LIFETIME_S,
            background=None,
        )
    )
    cuts = physics.good_cuts(physics.cross_sections(scene))
    row |= {"plume_from": scene.wind_from_degree, "cuts": len(cuts)}
    if len(cuts) < 4:
        return row | {"result": "no clear plume"}

    nox = units.no2_mol_to_kg(cuts["emission_mol_s"]) * nox_per_no2(cuts["distance_m"] / speed)
    nox = units.kg_per_s_to_kg_per_h(nox)
    return row | {"nox_kg_h": nox.median(), "spread_kg_h": nox.std(), "result": "good"}
