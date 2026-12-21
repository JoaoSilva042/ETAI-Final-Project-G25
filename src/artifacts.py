"""Saves and loads the trained models and their metadata.

There are two variants, in artifacts/models/<variant>/:
    dev  -> fitted on the development period only; evaluated on the holdout
    full -> refitted on every cleaned row; used by predict.py and client.py
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from src.utils import resolve_path

TASK_FILES = {"classification": "classifier.joblib", "regression": "regressor.joblib"}


def _get_pkg_version(pkg_name: str) -> str:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def variant_dir(config: dict, variant: str) -> Path:
    return resolve_path(config["artifacts"]["models_dir"]) / variant


def save_task_model(pipeline: object, task: str, config: dict, variant: str) -> Path:
    folder = variant_dir(config, variant)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / TASK_FILES[task]
    joblib.dump(pipeline, path)
    return path


def update_metadata(config: dict, variant: str, **fields) -> Path:
    """Adds fields to metadata.json and keeps the ones already there."""
    folder = variant_dir(config, variant)
    folder.mkdir(parents=True, exist_ok=True)
    meta_path = folder / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    meta.update(fields)
    # load_artifacts warns if the model is loaded with another scikit-learn version
    meta["library_versions"] = {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "xgboost": _get_pkg_version("xgboost"),
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path


def load_artifacts(config: dict, variant: str) -> tuple[object, object, dict]:
    folder = variant_dir(config, variant)
    clf_path = folder / TASK_FILES["classification"]
    reg_path = folder / TASK_FILES["regression"]
    meta_path = folder / "metadata.json"
    for p in (clf_path, reg_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing artifact: {p}. Run training first: python main.py --final")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    saved = metadata.get("library_versions", {}).get("scikit-learn")
    if saved and saved != sklearn.__version__:
        warnings.warn(
            f"scikit-learn version differs from training (trained={saved}, current={sklearn.__version__}).",
            RuntimeWarning,
        )
    return joblib.load(clf_path), joblib.load(reg_path), metadata
