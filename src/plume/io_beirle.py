""" "Read NOx pt src catalog (Beirle et al. 2023) :)"""

import pandas as pd


def read_catalog(path):
    return pd.read_csv(path, comment="#")


def sources_in_box(catalog, lat_min, lat_max, lon_min, lon_max):
    inside = catalog["lat"].between(lat_min, lat_max) & catalog["lon"].between(lon_min, lon_max)
    return catalog[inside]
