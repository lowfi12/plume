import pytest

from plume import config


def test_missing_secret_gives_clear_error(monkeypatch):
    monkeypatch.delenv("ENTSOE_TOKEN", raising=False)
    with pytest.raises(config.MissingSecretError, match="ENTSOE_TOKEN"):
        config.get_secret("ENTSOE_TOKEN")


def test_secret_is_read(monkeypatch):
    monkeypatch.setenv("ENTSOE_TOKEN", "abc123")
    assert config.get_secret("ENTSOE_TOKEN") == "abc123"
