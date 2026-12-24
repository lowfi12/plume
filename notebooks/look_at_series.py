import matplotlib.pyplot as plt
import pandas as pd

from plume import config

known = {2020: 1851, 2021: 1686, 2025: 1676}

data = pd.read_csv(
    config.REPO_ROOT / "data" / "processed" / "physics_obiliq.csv",
    parse_dates=["time"],
)

good = data[data["result"] == "good"]

seasons = good.resample("QS", on="time")["nox_kg_h"].agg(["median", "count"])
seasons = seasons[seasons["count"] >= 8]

season_dates = seasons.index + pd.Timedelta(days=45)

fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")

ax.scatter(
    good["time"],
    good["nox_kg_h"],
    s=14,
    color="silver",
    label="one satellite pass over Obiliq",
)

ax.plot(
    season_dates,
    seasons["median"],
    "o-",
    color="indigo",
    label="middle value of every 3 months",
)

for i, (year, value) in enumerate(known.items()):
    ax.hlines(
        value,
        pd.Timestamp(year, 1, 1),
        pd.Timestamp(year, 12, 31),
        color="darkorange",
        lw=3,
        label="yearly average published by others" if i == 0 else None,
    )

ax.set_ylim(-500, 4500)
ax.set_ylabel("NOx (kg/h)")
ax.set_title("Physics measurements", fontsize=16, pad=34)

ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False)

output = config.REPO_ROOT / "outputs" / "obiliq_series.png"
fig.savefig(output, dpi=150)

print(seasons.round().to_string())

outside = ((good["nox_kg_h"] > 4500) | (good["nox_kg_h"] < -500)).sum()

print(f"{outside} images outside the plot")
print(f"saved {output}")
