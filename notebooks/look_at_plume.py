import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from matplotlib.collections import PolyCollection

from plume import config, io_era5

FOLDER = config.REPO_ROOT / "data" / "raw" / "tropomi" / "obiliq" / "2021-07"
PLACES = {
    "Kosova A": (42.676454, 21.085922),
    "Kosova B": (42.69312, 21.056002),
    "Prishtina": (42.6629, 21.1655),
}


def read(path):
    """Pixel corners"""
    with netCDF4.Dataset(path) as nc:
        product = nc["PRODUCT"]
        places = nc["PRODUCT/SUPPORT_DATA/GEOLOCATIONS"]
        no2 = np.ma.filled(product["nitrogendioxide_tropospheric_column"][:], np.nan).ravel()
        quality = np.ma.filled(product["qa_value"][:], 0).ravel()
        lat = np.ma.filled(places["latitude_bounds"][:], np.nan).reshape(-1, 4)
        lon = np.ma.filled(places["longitude_bounds"][:], np.nan).reshape(-1, 4)
    good = (quality >= 0.75) & np.isfinite(no2) & np.isfinite(lat).all(axis=1)
    return lat[good], lon[good], no2[good]


def pixels_near(lat, lon):
    """How many good pixels sit within about 30 km of the plants."""
    near_lat = abs(lat.mean(axis=1) - 42.685) < 0.27
    near_lon = abs(lon.mean(axis=1) - 21.07) < 0.37
    return (near_lat & near_lon).sum()


days = []
for path in sorted(FOLDER.glob("*.nc*")):
    lat, lon, no2 = read(path)
    days.append((pixels_near(lat, lon), path, lat, lon, no2))
days.sort(key=lambda day: day[0], reverse=True)

fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharex=True, sharey=True, layout="constrained")
for ax, (count, path, lat, lon, no2) in zip(axes.flat, days):
    corners = np.stack([lon, lat], axis=-1)
    image = PolyCollection(corners, array=no2 * 1e6, cmap="viridis", edgecolors="face")
    image.set_clim(0, 100)
    ax.add_collection(image)
    for name, (place_lat, place_lon) in PLACES.items():
        marker = "s" if name == "Prishtina" else "^"
        ax.plot(place_lon, place_lat, marker, color="red", markeredgecolor="white", label=name)
    ax.set_xlim(20.4, 21.75)
    ax.set_ylim(42.2, 43.2)
    ax.set_aspect(1 / np.cos(np.radians(42.7)))
    ax.set_title(f"{io_era5.overpass_time(path):%d %B %Y, %H:%M} UTC ({count} pixels)")
axes[0, 0].legend(loc="upper left")
fig.colorbar(image, ax=axes, label="NO2 (µmol/m²)")

out = config.REPO_ROOT / "outputs" / "first_plumes.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=150)
print(f"saved {out}")
