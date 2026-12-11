"""
src/config.py — loads config.yaml once and exposes it to every script.

Why: dates, tickers and the target definition must have ONE source of truth.
If training and the app read different values, their features silently differ.

Usage:
    from src.config import CFG, ROOT, path
    CFG["target"]["multiplier"]      # -> 1.5
    path("raw_dir")                  # -> absolute Path to data/raw
"""
from pathlib import Path

import yaml

# Project root = the folder that contains config.yaml (one level above src/).
ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)


def path(key: str) -> Path:
    """Absolute path for an entry in config.yaml's `paths:` section."""
    return ROOT / CFG["paths"][key]


def assets_table():
    """The asset list as a pandas DataFrame (one row per asset)."""
    import pandas as pd  # imported lazily so config loading stays light

    return pd.DataFrame(CFG["assets"])
