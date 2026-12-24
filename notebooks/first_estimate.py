import ddeq
import numpy as np

from plume import config, io_era5, io_tropomi, physics, units
from plume.synthetic import Scene

RAW = config.REPO_ROOT / "data" / "raw"
PLANTS_LAT, PLANTS_LON = 42.685, 21.07
LIFETIME_S = 2.5 * 3600
NOX_PER_NO2 = 1.32
DAYS = ["2021-10-25", "2021-01-01", "2021-02-28", "2021-05-09", "2021-09-07"]


def file_of(day):
    paths = (RAW / "tropomi" / "obiliq" / day[:7]).glob("*.nc*")
    times = {path: io_era5.overpass_time(path) for path in paths}
    that_day = [path for path, time in times.items() if time and str(time.date()) == day]
    return max(that_day, key=lambda path: io_tropomi.pixels_near(*io_tropomi.read(path)[:2]))


def wind_at(time):
    month = f"{time:%Y-%m}"
    wind = ddeq.era5.read(
        sng_filename=RAW / "era5" / "obiliq" / f"{month}_surface.nc",
        lvl_filename=RAW / "era5" / "obiliq" / f"{month}_pressure.nc",
        method="GNFR-A",
        times=[time],
    ).sel(lat=42.75, lon=21.0)
    return wind.speed.item(), wind.direction.item()


def real_scene(path):
    lat, lon, no2 = io_tropomi.read(path)
    speed, came_from = wind_at(io_era5.overpass_time(path))
    return Scene(
        x=(lon.mean(axis=1) - PLANTS_LON) * 111_320 * np.cos(np.deg2rad(PLANTS_LAT)),
        y=(lat.mean(axis=1) - PLANTS_LAT) * 111_320,
        no2=no2,
        no2_std=None,
        sources=[],
        u=speed,
        wind_from_degree=came_from,
        tau_s=LIFETIME_S,
        background=None,
    )


def nox_per_no2(seconds):
    """Total NOx for each NO2 (Meier et al. 2024)."""
    return 1.6 * np.exp(-seconds / 1638) + 1.31


def nox_kg_per_h(mol_per_s, seconds):
    """NO2 in mol/s to NOx in kg/h."""
    return units.kg_per_s_to_kg_per_h(units.no2_mol_to_kg(mol_per_s)) * nox_per_no2(seconds)


for day in DAYS:
    scene = real_scene(file_of(day))
    cuts = physics.cross_sections(scene)
    seconds = cuts["distance_m"] / scene.u
    cuts["nox_kg_h"] = nox_kg_per_h(cuts["emission_mol_s"], seconds)
    print(f"\n{day}, wind {scene.u:.1f} m/s, median {cuts['nox_kg_h'].median():.0f} kg/h of NOx")
    print(cuts[["distance_m", "middle_m", "width_m", "nox_kg_h"]].round().to_string(index=False))
