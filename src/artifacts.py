"""Saves and loads the trained models and their metadata.

There are two variants, in artifacts/models/<variant>/:
    dev  -> fitted on the development period only; evaluated on the holdout
    full -> refitted on every cleaned row; used by predict.py and client.py
"""

from __future__ import annotations

import copy
import importlib.metadata
import json
import platform
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.utils import resolve_path

TASK_FILES = {"classification": "classifier.joblib", "regression": "regressor.joblib"}


def _get_pkg_version(pkg_name: str) -> str:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def variant_dir(config: dict, variant: str) -> Path:
    return resolve_path(config["artifacts"]["models_dir"]) / variant


def _xgboost_model(model):
    """The XGBoost model in the last pipeline step, or None. With log_target it is inside a TransformedTargetRegressor."""
    inner = getattr(model, "regressor_", model)
    return inner if hasattr(inner, "save_model") else None


def save_task_model(pipeline: object, task: str, config: dict, variant: str) -> Path:
    folder = variant_dir(config, variant)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / TASK_FILES[task]
    model = pipeline[-1]
    xgb_model = _xgboost_model(model)
    if xgb_model is not None:
        # A pickled XGBoost model may not load on another operating system, so it is saved in
        # XGBoost's own JSON format and the pickle keeps only an unfitted copy of it
        xgb_model.save_model(path.with_suffix(".json"))
        if xgb_model is model:
            model = clone(model)
        else:
            model = copy.copy(model)
            model.regressor_ = clone(xgb_model)
        pipeline = Pipeline(pipeline.steps[:-1] + [(pipeline.steps[-1][0], model)])
    else:
        path.with_suffix(".json").unlink(missing_ok=True)  # left by an earlier XGBoost run
    joblib.dump(pipeline, path)
    return path


def load_task_model(path: Path) -> object:
    pipeline = joblib.load(path)
    if path.with_suffix(".json").is_file():
        _xgboost_model(pipeline[-1]).load_model(path.with_suffix(".json"))
    return pipeline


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
    return load_task_model(clf_path), load_task_model(reg_path), metadata
