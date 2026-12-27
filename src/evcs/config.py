"""Load config.yaml and .env; resolve project paths."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / "config.yaml"

load_dotenv(ROOT / ".env")


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    with open(CONFIG_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(key: str) -> Path:
    """Absolute path for a key under `paths:` in config.yaml; the folder is created if missing."""
    p = ROOT / load_config()["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def nrel_api_key() -> str:
    """NREL key from .env; falls back to the rate-limited DEMO_KEY."""
    return os.getenv("NREL_API_KEY", "").strip() or "DEMO_KEY"


def census_api_key() -> str | None:
    """Census Data API key from .env (the API now redirects keyless requests)."""
    return os.getenv("CENSUS_API_KEY", "").strip() or None


RANDOM_STATE: int = load_config()["project"]["random_state"]
