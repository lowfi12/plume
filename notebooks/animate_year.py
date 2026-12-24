import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import PolyCollection

from plume import config, io_era5, io_tropomi

YEAR = 2021
DAYS_PER_MONTH = 3
BPM = 120

TROPOMI = config.REPO_ROOT / "data" / "raw" / "tropomi" / "obiliq"
OUT = config.REPO_ROOT / "outputs" / f"year_{YEAR}.gif"
PLACES = {
    "Kosova A": (42.676454, 21.085922, "^"),
    "Kosova B": (42.69312, 21.056002, "^"),
    "Prishtina": (42.6629, 21.1655, "s"),
}


# picks a top 3 clearest days :3
def clearest_days(folder):
    best = {}
    for path in folder.glob("*.nc*"):
        time = io_era5.overpass_time(path)
        if time is None:
            continue
        lat, lon, no2 = io_tropomi.read(path)
        count = io_tropomi.pixels_near(lat, lon)
        if time.date() not in best or count > best[time.date()][0]:
            best[time.date()] = (count, time, lat, lon, no2)
    clearest = sorted(best.values(), key=lambda day: day[0], reverse=True)[:DAYS_PER_MONTH]
    return sorted(clearest, key=lambda day: day[1])


def set_up_map():
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    pixels = PolyCollection([], cmap="viridis", edgecolors="face")
    pixels.set_clim(0, 100)
    ax.add_collection(pixels)
    for name, (lat, lon, marker) in PLACES.items():
        ax.plot(lon, lat, marker, color="red", markeredgecolor="white", label=name)
    ax.set_xlim(20.4, 21.75)
    ax.set_ylim(42.2, 43.2)
    ax.set_aspect(1 / np.cos(np.radians(42.7)))
    ax.legend(loc="upper left")
    fig.colorbar(pixels, label="NO2 (µmol/m²)")
    return fig, ax, pixels


def main():
    days = []
    for folder in sorted(TROPOMI.glob(f"{YEAR}-*")):
        days += clearest_days(folder)
        print(f"{folder.name}: done")

    fig, ax, pixels = set_up_map()

    def draw(day):
        _count, time, lat, lon, no2 = day
        pixels.set_verts(np.stack([lon, lat], axis=-1))
        pixels.set_array(no2 * 1e6)
        ax.set_title(f"{time:%d %B %Y}", fontsize=16)

    OUT.parent.mkdir(exist_ok=True)
    movie = FuncAnimation(fig, draw, frames=days, init_func=lambda: None)
    movie.save(OUT, writer=PillowWriter(fps=BPM / 60), dpi=150)
    print(f"saved {OUT}: {len(days)} days, {len(days) * 60 / BPM:.0f} seconds")


if __name__ == "__main__":
    main()
