import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plume import config

PUBLISHED = {2020: 1851, 2021: 1686, 2025: 1676}
OUTAGES = [
    ("A5 off", "2022-07-01", "2023-05-31", 3380),
    ("B1 overhaul", "2025-03-23", "2025-04-24", 3380),
    ("B2 upgrade", "2025-04-28", "2025-10-08", 3180),
    ("B1 off", "2026-04-01", "2026-12-15", 3380),
    ("B2 off too", "2026-05-02", "2026-06-03", 3180),
]


def spread(values):
    random = np.random.default_rng(0)
    draws = random.choice(values, (2000, len(values)))
    return np.percentile(np.median(draws, axis=1), [5, 95])


data = pd.read_csv(
    config.REPO_ROOT / "data" / "processed" / "obiliq_corrected.csv", parse_dates=["time"]
)

months = data.resample("MS", on="time")["trees"].agg(["median", "count"])
months = months[months["count"] >= 5]

seasons = data.resample("QS", on="time")["trees"]
middle = seasons.median()[seasons.count() >= 8]
low, high = np.array([spread(seasons.get_group(start).to_numpy()) for start in middle.index]).T
dates = middle.index + pd.Timedelta(days=45)

fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")

for name, start, end, height in OUTAGES:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    ax.axvspan(start, end, color="crimson", alpha=0.12, lw=0)
    ax.text(start + (end - start) / 2, height, name, ha="center", va="top", color="dimgray")

ax.fill_between(dates, low, high, color="indigo", alpha=0.15, lw=0, label="90% range")
ax.plot(dates, middle, "o-", color="indigo", lw=2, ms=7, label="middle value of every 3 months")
ax.scatter(
    months.index + pd.Timedelta(days=15),
    months["median"],
    s=22,
    color="gray",
    label="middle value of one month",
)
ax.hlines(
    list(PUBLISHED.values()),
    [pd.Timestamp(year, 1, 1) for year in PUBLISHED],
    [pd.Timestamp(year, 12, 31) for year in PUBLISHED],
    color="darkorange",
    lw=3,
    label="yearly average published by others",
)

ax.set_ylim(0, 3500)
ax.set_xlim(pd.Timestamp(2019, 7, 1), pd.Timestamp(2027, 1, 1))
ax.set_ylabel("NOx from the plants (kg/h)")
ax.set_title("First Correction", fontsize=16, pad=34)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=4, frameon=False)

output = config.REPO_ROOT / "outputs" / "obiliq_outages.png"
output.parent.mkdir(exist_ok=True)
fig.savefig(output, dpi=150)

print("the 8 lowest months:")
print(months.sort_values("median").head(8).round().to_string())
print(f"{(months['median'] > 3500).sum()} months outside the plot")
print(f"saved {output}")
