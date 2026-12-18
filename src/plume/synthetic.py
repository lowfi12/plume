# column = Q ÷ (u × √(2π) × σ) × e^(−n² ÷ 2σ²)
# HELLO GAUS!!!
# okay this is really cool
## so essentially, smoke from a chimney is not a uniform
# singular straight line, it gets carried by the wind in stripes, and the stripe
# gets wider the further it travels because air keeps sending it sideways
# if u cut across the stripe at some distance downwind and measure how much NO2 sits above each point along that cut
## u get a gaussian hump, or a bell curve :3
## Its sigma ^ first line

"""this entire thing is essentially the gaussian curve. Basically, smoke that comes out of a chimney gets spread by the wind in a stripe that gets wider and wider corresponding to the distance it travels. You cut across the stripe at whatever point downwind and u measure how much NO2 sits above each point along that cut, so you get a gaussian hump, a lot in the middle, less in the edges. Add everything under that hump, all the NO2 across the plume at once distance and you get Q/u (or the emission, how much comes out per second, divided by wind speed). Its pretty cool, because the stronger the wind, the bigger the stretch of the smoke over more meters, so there's less per meter. This is line density. Also, x points east, y points north (in meters), wind direction means where the wind comes from in degrees clockwise from the north (i stole this from ERA5 and weather stations)"""

from dataclasses import dataclass

import numpy as np

PIXEL_DX_M = 3500.0
PIXEL_DY_M = 5500.0


@dataclass
class Source:
    x_m: float
    y_m: float
    Q: float


@dataclass
class Scene:
    x: np.ndarray
    y: np.ndarray
    no2: np.ndarray
    no2_std: np.ndarray
    sources: list[Source]
    u: float
    wind_from_degree: float
    tau_s: float | None
    background: float


def plume_width(s, sigma0=1000.0, growth=0.1):
    return sigma0 + growth * np.maximum(s, 0.0)


def plume_column(x, y, source, u, wind_from_degree, tau_s=None, sigma0=1000.0, growth=0.1):
    to = np.deg2rad(wind_from_degree + 180.0)
    ex, ey = np.sin(to), np.cos(to)

    dx = x - source.x_m
    dy = y - source.y_m
    s = dx * ex + dy * ey
    n = -dx * ey + dy * ex

    sigma = plume_width(s, sigma0, growth)
    column = source.Q / (u * np.sqrt(2 * np.pi) * sigma) * np.exp(-(n**2) / (2 * sigma**2))
    if tau_s is not None:
        column = column * np.exp(-np.maximum(s, 0.0) / (u * tau_s))
    return np.where(s > 0, column, 0.0)


def make_scene(
    sources,
    u,
    wind_from_degree,
    *,
    nx=29,
    ny=19,
    tau_s=None,
    background=0.0,
    noise_std=0.0,
    seed=None,
    sigma0=1000.0,
    growth=0.1,
    oversample=10,
):
    # s1
    x_edges = (np.arange(nx + 1) - nx / 2) * PIXEL_DX_M
    y_edges = (np.arange(ny + 1) - ny / 2) * PIXEL_DY_M

    # s2
    fx = (np.arange(oversample) + 0.5) / oversample
    sub_x = (x_edges[:-1, None] + fx[None, :] * PIXEL_DX_M).ravel()
    sub_y = (y_edges[:-1, None] + fx[None, :] * PIXEL_DY_M).ravel()
    sx, sy = np.meshgrid(sub_x, sub_y)

    # s3
    fine = np.zeros_like(sx)
    for source in sources:
        fine += plume_column(sx, sy, source, u, wind_from_degree, tau_s, sigma0, growth)

    # s4
    no2 = fine.reshape(ny, oversample, nx, oversample).mean(axis=(1, 3))
    no2 = no2 + background

    # s5
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        no2 = no2 + rng.normal(0.0, noise_std, size=no2.shape)

    # s6
    x, y = np.meshgrid((x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2)
    return Scene(
        x=x,
        y=y,
        no2=no2,
        no2_std=np.full_like(no2, noise_std),
        sources=list(sources),
        u=u,
        wind_from_degree=wind_from_degree,
        tau_s=tau_s,
        background=background,
    )
