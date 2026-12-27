"""Project settings: secret keys from .env, and the list of sites from config/sites.toml."""

import os
import re
import tomllib
from pathlib import Path

from dotenv import load_dotenv

# this file is src/plume/config.py, so two folders up is the repo itself
REPO_ROOT = Path(__file__).resolve().parents[2]
SITES_FILE = REPO_ROOT / "config" / "sites.toml"
VALID_ROLES = {"target", "city", "train", "cluster"}

# copies the KEY=value lines from .env into the environment (does nothing if .env is missing)
load_dotenv(REPO_ROOT / ".env")


class MissingSecretError(RuntimeError):
    """Raised when a key the code needs isn't in .env."""


def get_secret(name: str) -> str:
    """Return a key from .env, or stop with a message that says how to fix it."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise MissingSecretError(
            f"{name} is missing. Copy .env.example to .env and fill in the line {name}=..."
        )
    return value


def load_sites(path: Path = SITES_FILE) -> list[dict]:
    """Read every [[site]] block from sites.toml and check its role is one we know."""
    with open(path, "rb") as f:
        sites = tomllib.load(f)["site"]
    for site in sites:
        if site["role"] not in VALID_ROLES:
            raise ValueError(f"{site['name']} has unknown role {site['role']!r}")
    return sites


def sites_with_role(role: str, path: Path = SITES_FILE) -> list[dict]:
    """Only the sites with this role, e.g. sites_with_role("target")."""
    return [site for site in load_sites(path) if site["role"] == role]


def slug(name: str) -> str:
    """The folder name of a plant: Milton R. Young -> milton_r_young."""
    return re.sub(r"\W+", "_", name.lower())
