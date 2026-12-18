import numpy as np
import pytest

from plume import units


def test_kosovo_2025_total():
    kg_s = units.tonnes_per_year_to_kg_per_s(14_681)
    assert kg_s == pytest.approx(0.4655, abs=1e-4)
    assert units.kg_per_s_to_kg_per_h(kg_s) == pytest.approx(1676, abs=1)


def test_pounds():
    assert units.lb_to_kg(1) == 0.45359237
    assert units.short_tons_to_kg(1) == pytest.approx(2000 * 0.45359237)


def test_no2_molar_mass():
    assert units.no2_mol_to_kg(1.0) == pytest.approx(0.0460055)


@pytest.mark.parametrize(
    "there, back",
    [
        (units.lb_to_kg, units.kg_to_lb),
        (units.short_tons_to_kg, units.kg_to_short_tons),
        (units.tonnes_per_year_to_kg_per_s, units.kg_per_s_to_tonnes_per_year),
        (units.kg_per_s_to_kg_per_h, units.kg_per_h_to_kg_per_s),
        (units.no2_mol_to_kg, units.no2_kg_to_mol),
    ],
)
def test_round_trip(there, back):
    values = np.array([0.0, 1e-5, 1.0, 14_681.0, 3.2e6])
    np.testing.assert_allclose(back(there(values)), values, rtol=1e-12)
