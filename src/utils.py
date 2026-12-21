"""Project root, paths and config loading."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path_str) -> Path:
    
    p = Path(path_str)
    return p if p.is_absolute() else ROOT / p


def load_config(path=None) -> dict:
    path = Path(path).expanduser().resolve() if path else ROOT / "config.yaml"
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)
