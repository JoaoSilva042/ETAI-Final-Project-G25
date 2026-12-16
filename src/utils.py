#Utilitários partilhados: raiz do projeto, caminhos e leitura da config.
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path_str) -> Path:
    #Caminhos da config são relativos à raiz do projeto, não ao diretório atual.
    p = Path(path_str)
    return p if p.is_absolute() else ROOT / p


def load_config(path=None) -> dict:
    path = Path(path).expanduser().resolve() if path else ROOT / "config.yaml"
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)