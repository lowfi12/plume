import numpy as np

from plume.overpass import LIFETIME_S, nox_per_no2
from plume.synthetic import Source, plume_column

PLANTS = Source(x_m=0, y_m=0, Q=1)
PRISHTINA = Source(x_m=7_800, y_m=-2_460, Q=1)

PLANTS_WIDTH_M = 2_000
PRISHTINA_WIDTH_M = 3_500

OBILIQ = [(PLANTS, PLANTS_WIDTH_M), (PRISHTINA, PRISHTINA_WIDTH_M)]


def no2_from(source, width, x, y, speed, wind_from, growth):
    no2 = plume_column(x, y, source, speed, wind_from, LIFETIME_S, width, growth)
    distance = np.hypot(x - source.x_m, y - source.y_m)
    return no2 / nox_per_no2(distance / speed)


def split(x, y, no2, speed, wind_from, places=OBILIQ):
    near = np.hypot(x, y) < 40_000
    x, y, no2 = x[near], y[near], no2[near]

    background = [np.full(x.size, 1e-5), x * 1e-10, y * 1e-10]
    lowest_error = np.inf

    for turn in range(-30, 31, 5):
        for growth in (0.05, 0.1, 0.15, 0.2, 0.3):
            wind = (speed, wind_from + turn, growth)
            plumes = [no2_from(source, width, x, y, *wind) for source, width in places]

            parts = np.column_stack(plumes + background)
            fit = np.linalg.lstsq(parts, no2, rcond=None)[0]
            error = ((parts @ fit - no2) ** 2).sum()

            if error < lowest_error:
                lowest_error = error
                best = fit

    return best[: len(places)]
