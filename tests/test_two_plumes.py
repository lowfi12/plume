import numpy as np
import pytest

from plume import two_plumes
from plume.synthetic import Source, make_scene

U = 5.0
TAU = 2.5 * 3600
BACKGROUND = 3e-5


def no2_of(source, wind_from, width):
    scene = make_scene([source], U, wind_from, tau_s=TAU, sigma0=width)
    seconds = np.hypot(scene.x - source.x_m, scene.y - source.y_m) / U
    return scene, scene.no2 / (1.6 * np.exp(-seconds / 1638) + 1.31)


def split_scene(plants, other, wind_from, width, off_by=0, **places):
    scene, no2 = no2_of(plants, wind_from, 2_000)
    no2 = no2 + no2_of(other, wind_from, width)[1] + BACKGROUND
    return two_plumes.split(
        scene.x.ravel(), scene.y.ravel(), no2.ravel(), U, wind_from + off_by, **places
    )


@pytest.mark.parametrize("wind_from", [0, 45, 180, 225])
@pytest.mark.parametrize("off_by", [0, 15])
def test_splits_the_plants_from_prishtina(wind_from, off_by):
    prishtina = Source(7_800, -2_460, 3.0)
    plants, city = split_scene(Source(0, 0, 10.0), prishtina, wind_from, 3_500, off_by)
    assert plants == pytest.approx(10, rel=0.1)
    assert city == pytest.approx(3, rel=0.2)


def test_no_city_gives_no_city():
    nothing = Source(7_800, -2_460, 0.0)
    plants, city = split_scene(Source(0, 0, 10.0), nothing, 0, 3_500)
    assert plants == pytest.approx(10, rel=0.1)
    assert city == pytest.approx(0, abs=0.5)


def test_any_list_of_places():
    places = [(Source(0, 0, 1), 2_000), (Source(-16_000, 5_000, 1), 2_000)]
    neighbour = Source(-16_000, 5_000, 20.0)
    amounts = split_scene(Source(0, 0, 10.0), neighbour, 0, 2_000, places=places)
    assert amounts == pytest.approx([10, 20], rel=0.1)
