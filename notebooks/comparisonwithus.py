import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from plume import config

PROCESSED = config.REPO_ROOT / "data" / "processed"
KOSOVO_KG = 14_338_000
RED, NAVY = "#FF0000", "#000080"
BACKGROUND = LinearSegmentedColormap.from_list("", ["#8C8C8C", "#F2F2F2"])
plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]

names = {site["facility_id"]: site["name"] for site in config.load_sites() if "facility_id" in site}
hours = pd.read_parquet(PROCESSED / "campd_hourly_2023.parquet").groupby("facility_id")
power = pd.read_csv(PROCESSED / "kosovo_units.csv", parse_dates=["time"], index_col="time")

# thousand tonnes and TWh, so both fit on one scale
plants = hours[["nox_kg_h", "gross_load_mw"]].sum().rename(index=names) / 1e6
plants.columns = ["nox", "twh"]
us = plants.mean()
plants.loc["Kosova A + B"] = [KOSOVO_KG / 1e6, power.loc["2025"].sum().sum() / 1e6]
plants = plants.loc[(plants["twh"] / plants["nox"]).sort_values().index]

fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
ax.imshow(
    [[0], [1]],
    cmap=BACKGROUND,
    extent=(0, 1, 0, 1),
    transform=ax.transAxes,
    aspect="auto",
    interpolation="bicubic",
)
edge = {"edgecolor": "black", "lw": 0.6, "zorder": 3}
ax.bar(plants.index, plants["nox"], width=0.8, color=RED, label="NOx", **edge)
ax.bar(plants.index, plants["twh"], width=0.4, color=NAVY, label="electricity", **edge)

average = {"fontsize": 10, "fontweight": "bold", "zorder": 5}
ax.axhline(us["nox"], color="#800000", lw=1.2, ls="--", zorder=4)
ax.axhline(us["twh"], color="#0066FF", lw=1.2, ls="--", zorder=4)
nox_text = f"US average: {us['nox'] * 1000:,.0f} t of NOx"
ax.text(5.6, us["nox"] + 0.15, nox_text, color="#800000", **average)
ax.text(5.6, us["twh"] + 0.15, f"US average: {us['twh']:.1f} TWh", color="#0066FF", **average)

ax.set_xlim(-0.7, len(plants) - 0.3)
ax.set_ylim(0, 18)
ax.set_yticks(range(0, 19, 2))
ax.yaxis.set_major_formatter(lambda nox, _: f"{nox * 1000:,.0f} t")
right = ax.secondary_yaxis("right")
right.set_yticks(range(0, 19, 2))
right.yaxis.set_major_formatter("{x:.0f} TWh")

ax.grid(axis="y", color="#404040", lw=0.6, zorder=1)
ax.tick_params(axis="x", labelsize=9, labelrotation=90, length=0)
ax.tick_params(axis="y", labelsize=9, labelcolor="#CC0000")
right.tick_params(labelsize=9, labelcolor=NAVY)
ax.get_xticklabels()[0].set_fontweight("bold")
ax.spines[:].set_color("#404040")
right.spines[:].set_visible(False)

fig.suptitle("Comparing K-A and K-B with US coal plants", fontsize=13, fontweight="bold")
ax.set_title("In one year (Kosovo 2025, US 2023)", loc="left", fontsize=9)
ax.legend(loc="upper center", ncols=2, edgecolor="black", fancybox=False, framealpha=1)
fig.tight_layout()

output = config.REPO_ROOT / "docs" / "kosovo_vs_us.png"
fig.savefig(output)
print(f"saved {output}")
