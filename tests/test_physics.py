import numpy as np
import pytest

from plume import synthetic
from plume.synthetic import Source, make_scene

physics = pytest.importorskip("plume.physics")

Q = 10.0
U = 5.0
TAU = 2.5 * 3600
NOISE = 1e-5
BACKGROUND = 3e-5


def recover(scene):
    return physics.estimate_emission(scene)


def test_noiseless_west_wind():
    scene = make_scene([Source(0, 0, Q)], U, 270, background=BACKGROUND)
    assert recover(scene) == pytest.approx(Q, rel=0.02)


def test_realistic_noise():
    estimates = []
    for seed in range(50):
        scene = make_scene(
            [Source(0, 0, Q)], U, 270, background=BACKGROUND, noise_std=NOISE, seed=seed
        )
        estimates.append(recover(scene))
    assert np.mean(estimates) == pytest.approx(Q, rel=0.15)


@pytest.mark.parametrize("wind_from", [0, 45, 135, 200, 330])
def test_any_wind_direction(wind_from):
    scene = make_scene([Source(0, 0, Q)], U, wind_from, background=BACKGROUND)
    assert recover(scene) == pytest.approx(Q, rel=0.02)


def test_decay_corrected():
    scene = make_scene([Source(0, 0, Q)], U, 270, tau_s=TAU, background=BACKGROUND)
    assert recover(scene) == pytest.approx(Q, rel=0.05)


@pytest.mark.xfail(strict=True, reason="the cuts count the city too, two_plumes splits it")
def test_parallel_city_plume():
    scene = make_scene([Source(0, 0, Q), Source(0, -7000, 5.0)], U, 270, background=BACKGROUND)
    assert recover(scene) == pytest.approx(Q, rel=0.10)


@pytest.mark.parametrize("growth", [0.05, 0.2])
def test_plume_width_doesnt_matter(growth):
    scene = make_scene([Source(0, 0, Q)], U, 270, background=BACKGROUND, growth=growth)
    assert recover(scene) == pytest.approx(Q, rel=0.05)


@pytest.mark.parametrize("off_by", [-25, 20])
def test_wind_direction_a_bit_wrong(off_by):
    scene = make_scene([Source(0, 0, Q)], U, 270, background=BACKGROUND)
    scene.wind_from_degree += off_by
    assert recover(physics.turned_to_plume(scene)) == pytest.approx(Q, rel=0.05)


def test_wide_pixels_at_the_edge_still_work(monkeypatch):
    monkeypatch.setattr(synthetic, "PIXEL_DX_M", 10_000.0)
    scene = make_scene([Source(0, 0, Q)], U, 200, nx=17, background=BACKGROUND)
    cuts = physics.good_cuts(physics.cross_sections(scene))
    assert len(cuts) >= 4
    assert cuts["emission_mol_s"].median() == pytest.approx(Q, rel=0.10)
