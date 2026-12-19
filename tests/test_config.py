import math

import pytest

from plume import config


def test_missing_secret_gives_clear_error(monkeypatch):
    monkeypatch.delenv("ENTSOE_TOKEN", raising=False)
    with pytest.raises(config.MissingSecretError, match="ENTSOE_TOKEN"):
        config.get_secret("ENTSOE_TOKEN")


def test_secret_is_read(monkeypatch):
    monkeypatch.setenv("ENTSOE_TOKEN", "abc123")
    assert config.get_secret("ENTSOE_TOKEN") == "abc123"


def test_sites_roles():
    roles = [site["role"] for site in config.load_sites()]
    assert roles.count("target") == 2
    assert roles.count("city") == 1
    assert set(roles) <= config.VALID_ROLES


def test_ks_sites_coordinated():
    for site in config.load_sites():
        if site["country"] == "XK":
            assert 42.6 < site["lat"] < 42.75
            assert 21.0 < site["lon"] < 21.2


def km_between(a, b):
    dy = (b["lat"] - a["lat"]) * 111.32
    dx = (b["lon"] - a["lon"]) * 111.32 * math.cos(math.radians(a["lat"]))
    return math.hypot(dx, dy)


def test_geometry_matchesplan():
    sites = {site["name"]: site for site in config.load_sites()}
    a, b, city = sites["Kosova A"], sites["Kosova B"], sites["Prishtina"]
    assert km_between(a, b) == pytest.approx(3.1, abs=0.1)
    assert km_between(a, city) == pytest.approx(6.7, abs=0.1)
    assert km_between(b, city) == pytest.approx(9.6, abs=0.1)


def test_us_sites_have_ids_and_coordinates():
    for site in config.load_sites():
        if site["country"] == "US":
            assert isinstance(site["facility_id"], int)
            assert 30 < site["lat"] < 50
            assert -115 < site["lon"] < -80
