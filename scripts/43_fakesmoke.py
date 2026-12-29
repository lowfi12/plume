from concurrent.futures import ProcessPoolExecutor
from importlib import import_module

import numpy as np

from plume import physics, two_plumes, units
from plume.overpass import LIFETIME_S, nox_per_no2
from plume.synthetic import PIXEL_DX_M, PIXEL_DY_M, Scene, Source, plume_column

real = import_module("42_pictures")

OUT = real.train.PROCESSED / "fake_pictures.npz"
PLANTS = 2_000
IMAGES = 12


def make_plant(rng):
    return {
        "kg_h": 1_000 * np.exp(rng.normal(0, 0.45)),
        "lifetime_s": LIFETIME_S * np.exp(rng.normal(0, 0.45)),
        "seen": rng.uniform(0.5, 0.9),
    }


def make_pixels(rng):
    x = np.arange(-80_000, 80_000, PIXEL_DX_M) + rng.uniform(0, PIXEL_DX_M)
    y = np.arange(-80_000, 80_000, PIXEL_DY_M) + rng.uniform(0, PIXEL_DY_M)
    x, y = np.meshgrid(x, y)
    x, y = physics.along_wind(x.ravel(), y.ravel(), rng.uniform(0, 360))

    stripes = np.sin(x / rng.uniform(8_000, 20_000) + rng.uniform(0, 6))
    stripes += np.cos(y / rng.uniform(8_000, 20_000) + rng.uniform(0, 6))
    clear = stripes > rng.uniform(-2, 0.2)
    return x[clear], y[clear]


def dirty_air(rng, x, y):
    no2 = 2e-5 + rng.normal(0, 3e-10) * x + rng.normal(0, 3e-10) * y
    for _ in range(4):
        distance = np.hypot(x - rng.uniform(-60_000, 60_000), y - rng.uniform(-60_000, 60_000))
        size = rng.uniform(6_000, 20_000)
        no2 += rng.normal(0, 7e-6) * np.exp(-(distance**2) / (2 * size**2))
    return no2 + rng.normal(0, 1.3e-5, x.size)


def make_smoke(rng, plant, x, y, kg_h, wind_m_s, wind_from, season):
    mol_s = units.no2_kg_to_mol(units.kg_per_h_to_kg_per_s(kg_h * plant["seen"]))
    speed = wind_m_s * np.exp(rng.normal(0, 0.25))
    lifetime_s = plant["lifetime_s"] * np.exp(rng.normal(0.25 * -season, 0.25))
    smoke = plume_column(
        x,
        y,
        Source(x_m=0, y_m=0, Q=mol_s),
        speed,
        wind_from + rng.normal(0, 12),
        lifetime_s,
        sigma0=two_plumes.PLANTS_WIDTH_M,
        growth=0.12 * np.exp(rng.normal(0, 0.4)),
    )
    return smoke / nox_per_no2(np.hypot(x, y) / speed)


def make_image(rng, plant):
    """None when the real scripts would have thrown this image out"""
    x, y = make_pixels(rng)
    pixels = (np.hypot(x, y) < 30_000).sum()
    if pixels < 40:
        return None

    kg_h = plant["kg_h"] * np.exp(rng.normal(0, 0.2))
    wind_m_s = np.clip(rng.gamma(4, 1.3), 2, 12)
    wind_from = rng.uniform(0, 360)
    season = np.cos(rng.uniform(0, 2 * np.pi))
    no2 = make_smoke(rng, plant, x, y, kg_h, wind_m_s, wind_from, season) + dirty_air(rng, x, y)

    scene = Scene(x, y, no2, None, [], wind_m_s, wind_from, LIFETIME_S, None)
    turned = physics.turned_to_plume(scene)
    cuts = len(physics.good_cuts(physics.cross_sections(turned)))
    if cuts < 4:
        return None

    place = [(two_plumes.PLANTS, two_plumes.PLANTS_WIDTH_M)]
    split = two_plumes.split(x, y, no2, wind_m_s, wind_from, place)[0]
    guess = max(units.kg_per_s_to_kg_per_h(units.no2_mol_to_kg(split)), 50)

    downwind, side = physics.along_wind(x, y, turned.wind_from_degree)
    smoke = real.against_split(downwind, side, no2, wind_m_s, guess)
    size = np.full(x.size, np.hypot(PIXEL_DX_M, PIXEL_DY_M) / 2)
    picture = real.make_picture(downwind, side, size, smoke)

    turn = abs((turned.wind_from_degree - wind_from + 180) % 360 - 180)
    facts = [season, wind_m_s, pixels, cuts, turn, plant["seen"]]
    return picture, facts, np.log(kg_h * plant["seen"] / guess)


def make_images(number):
    rng = np.random.default_rng(number)
    plant = make_plant(rng)
    images = []
    while len(images) < IMAGES:
        image = make_image(rng, plant)
        if image is not None:
            images.append(image)
    return images


def main():
    with ProcessPoolExecutor() as workers:
        plants = list(workers.map(make_images, range(PLANTS), chunksize=20))

    pictures, facts, answers = zip(*[image for plant in plants for image in plant])
    pictures = np.stack(pictures).astype("float32")
    np.savez_compressed(
        OUT,
        pictures=pictures,
        facts=np.array(facts, "float32"),
        answers=np.array(answers, "float32"),
        plants=np.repeat(np.arange(PLANTS), IMAGES),
    )
    real.report(pictures)


if __name__ == "__main__":
    main()