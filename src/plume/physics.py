"""Cross sectional flux, what we do essentially cut across the plume at several distances downwind and for each cut we fit a Gaussian over the sloping bg and then take the area under the Gaussian, the line density in moles per meter of pollute. Line density times wind speed is the emission in mol/second"""

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

CUTS_M = np.arange(7_500, 40_000, 5_000)
CUT_LENGTH_M = 5_000
HALF_WIDTH_M = 40_000

## the above is essentially 1. Distance downwind of each cut and how far to each side a cut looks


def along_wind(x, y, wind_from_degree):
    """This turns the map so the wind blows along one axis"""
    towards = np.deg2rad(wind_from_degree + 180)
    east, north = np.sin(towards), np.cos(towards)
    downwind = x * east + y * north
    side = y * east - x * north
    return downwind, side


def hump(side, line_density, middle, width, level, slope):
    """this is the sloping background gauss"""
    bell = np.exp(-((side - middle) ** 2) / (2 * width**2)) / (np.sqrt(2 * np.pi) * width)
    return line_density * bell + level + slope * side


def fit_cut(side, no2):
    level = np.median(no2)
    near = np.abs(side) < 10_000
    guess = [max((no2[near] - level).max(), 1e-6) * 5_000, 0, 2_500, level, 0]
    lowest = [-np.inf, -10_000, 500, -np.inf, -np.inf]
    highest = [np.inf, 10_000, 10_000, np.inf, np.inf]
    scale = [1, 1_000, 1_000, 1e-5, 1e-9]
    best, _ = curve_fit(hump, side, no2, p0=guess, bounds=(lowest, highest), x_scale=scale)
    return best[:3]


def cross_sections(scene):
    downwind, side = along_wind(scene.x, scene.y, scene.wind_from_degree)
    rows = []
    for distance in CUTS_M:
        inside = (np.abs(downwind - distance) <= CUT_LENGTH_M / 2) & (np.abs(side) < HALF_WIDTH_M)
        if inside.sum()<10:
            continue
        line_density, middle, width = fit_cut(side[inside], scene.no2[inside])
        emission = line_density * scene.u
        if scene.tau_s is not None:
            emission *= np.exp(distance / (scene.u * scene.tau_s))
        rows.append((distance, line_density, middle, width, emission))
    return pd.DataFrame(
        rows, columns=["distance_m", "line_density", "middle_m", "width_m", "emission_mol_s"]
    )


def estimate_emission(scene):
    """this is the emission estimate in mol/s avg per cut"""
    return cross_sections(scene)["emission_mol_s"].mean()
