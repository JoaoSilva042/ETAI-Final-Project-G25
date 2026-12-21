import numpy as np
import optuna
from sklearn.base import clone
from sklearn.metrics import get_scorer

from src.validation import expanding_window_splits, inner_validation_starts


def suggest_params(trial, space):
    """Turns the search space of the config into the values Optuna picks for this trial."""
    params = {}
    for name, spec in space.items():
        if spec["type"] == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unknown parameter type for {name}: {spec['type']}")
    return params


def get_search_space(config, task):
    """Search space of the active model plus that of the active selection method."""
    task_cfg = config["tasks"][task]
    model_cfg = task_cfg["model"]
    spaces = config["tuning"]["search_spaces"]
    model_space = dict(spaces[task].get(model_cfg["type"], {}))
    # With log_target the model sits inside a TransformedTargetRegressor
    if task == "regression" and model_cfg.get("log_target", False):
        model_space = {k.replace("model__", "model__regressor__", 1): v for k, v in model_space.items()}

    sel_cfg = task_cfg["feature_selection"]
    select_space = spaces["feature_selection"][task].get(sel_cfg["method"], {}) if sel_cfg["enabled"] else {}
    return {**model_space, **select_space}


def inner_splits(dates_outer_train, outer_val_start, config):
    """Inner folds inside one outer training set. Positions are relative to that training set"""
    v = config["validation"]
    starts = inner_validation_starts(
        outer_val_start, v["inner"]["n_splits"], v["inner"]["validation_months"], v["horizon_days"]
    )
    return expanding_window_splits(dates_outer_train, starts, v["inner"]["validation_months"], v["horizon_days"])


def cv_score(pipeline, X, y, splits, scorer):
    """Mean score over the folds given; each fold fits a new copy of the pipeline."""
    scores = []
    for tr, va in splits:
        model = clone(pipeline).fit(X.iloc[tr], y.iloc[tr])
        scores.append(scorer(model, X.iloc[va], y.iloc[va]))
    return float(np.mean(scores))


def tune(pipeline, X, y, splits, config, task):
    """Searches the best hyperparameters with Optuna, scoring each trial on the splits given.

    Returns the best parameters and the study
    """
    task_cfg = config["tasks"][task]
    if not task_cfg["tune"]:  # the parameters in the config are used
        return {}, None
    tuning_cfg = config["tuning"]
    space = get_search_space(config, task)
    scorer = get_scorer(task_cfg["metric"])

    def objective(trial):
        params = suggest_params(trial, space)
        candidate = clone(pipeline).set_params(**params)
        return cv_score(candidate, X, y, splits, scorer)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",  # higher is always better
        sampler=optuna.samplers.TPESampler(seed=tuning_cfg["seed"]),
    )
    study.optimize(objective, n_trials=tuning_cfg["n_trials"])
    return study.best_params, study
