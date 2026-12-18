import numpy as np
import pytest

from plume.synthetic import PIXEL_DX_M, PIXEL_DY_M, Source, make_scene, plume_column

Q = 10.0
U = 5.0


@pytest.mark.parametrize("wind_from", [0, 45, 135, 200, 270, 330])
def test_line_density_q_u(wind_from):
    to = np.deg2rad(wind_from + 180)
    ex, ey = np.sin(to), np.cos(to)
    n = np.arange(-40_000, 40_000, 10.0)
    x = 20_000 * ex - n * ey
    y = 20_000 * ey + n * ex
    column = plume_column(x, y, Source(0, 0, Q), U, wind_from)
    assert np.trapezoid(column, n) == pytest.approx(Q / U, rel=1e-6)


def test_line_density_with_decay():
    tau = 2.5 * 3600
    n = np.arange(-40_000, 40_000, 10.0)
    x = np.full_like(n, 20_000)
    column = plume_column(x, n, Source(0, 0, Q), U, 270, tau_s=tau)
    expected = Q / U * np.exp(-20_000 / (U * tau))
    assert np.trapezoid(column, n) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    "wind_from, length_m",
    [
        (270, 14.5 * PIXEL_DX_M),
        (90, 14.5 * PIXEL_DX_M),
        (0, 9.5 * PIXEL_DY_M),
        (180, 9.5 * PIXEL_DY_M),
    ],
)
def test_pixels_hold_all_no2(wind_from, length_m):
    scene = make_scene([Source(0, 0, Q)], U, wind_from)
    total_mol = scene.no2.sum() * PIXEL_DX_M * PIXEL_DY_M
    assert total_mol == pytest.approx(Q / U * length_m, rel=1e-3)


def test_nothing_upwind():
    scene = make_scene([Source(0, 0, Q)], U, 270)
    assert np.all(scene.no2[scene.x < -PIXEL_DX_M] == 0)


def test_noise_and_background():
    scene = make_scene([Source(0, 0, Q)], U, 270, background=3e-5, noise_std=1e-5, seed=1)
    upwind = scene.no2[scene.x < -PIXEL_DX_M]
    assert upwind.mean() == pytest.approx(3e-5, abs=2e-6)
    assert upwind.std() == pytest.approx(1e-5, rel=0.15)


def test_same_seed_same_noise():
    a = make_scene([Source(0, 0, Q)], U, 270, noise_std=1e-5, seed=7)
    b = make_scene([Source(0, 0, Q)], U, 270, noise_std=1e-5, seed=7)
    np.testing.assert_array_equal(a.no2, b.no2)


def test_add_up():
    plant, city = Source(0, 0, Q), Source(0, -7000, 5.0)
    both = make_scene([plant, city], U, 270)
    alone = make_scene([plant], U, 270).no2 + make_scene([city], U, 270).no2
    np.testing.assert_allclose(both.no2, alone)
