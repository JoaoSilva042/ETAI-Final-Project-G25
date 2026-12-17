import numpy as np
import optuna
from sklearn.base import clone
from sklearn.metrics import get_scorer

from src.validation import expanding_window_splits, inner_validation_starts


def suggest_params(trial, space):
    """Traduz o search space da config em valores escolhidos pelo Optuna para este trial."""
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
    """Junta o espaço do modelo ativo com o do método de seleção ativo (opção b)."""
    task_cfg = config["tasks"][task]
    model_cfg = task_cfg["model"]
    spaces = config["tuning"]["search_spaces"]
    model_space = dict(spaces[task].get(model_cfg["type"], {}))
    # Com log_target o modelo fica dentro do TransformedTargetRegressor: model__x -> model__regressor__x
    if task == "regression" and model_cfg.get("log_target", False):
        model_space = {k.replace("model__", "model__regressor__", 1): v for k, v in model_space.items()}

    sel_cfg = task_cfg["feature_selection"]
    select_space = spaces["feature_selection"][task].get(sel_cfg["method"], {}) if sel_cfg["enabled"] else {}
    return {**model_space, **select_space}


def inner_splits(dates_outer_train, outer_val_start, config):
    """Inner folds DENTRO do treino de um outer fold. As posições são relativas a esse treino."""
    v = config["validation"]
    starts = inner_validation_starts(outer_val_start, v["inner"]["n_splits"],
                                     v["inner"]["validation_months"], v["horizon_days"])
    return expanding_window_splits(dates_outer_train, starts, v["inner"]["validation_months"], v["horizon_days"])


def cv_score(pipeline, X, y, splits, scorer):
    """Média do score nos folds dados. Cada fold treina uma cópia nova da pipeline (clone)."""
    scores = []
    for tr, va in splits:
        model = clone(pipeline).fit(X.iloc[tr], y.iloc[tr])
        scores.append(scorer(model, X.iloc[va], y.iloc[va]))
    return float(np.mean(scores))


def tune(pipeline, X, y, splits, config, task):
    """Procura os melhores hiperparâmetros com o Optuna, avaliando cada trial nos 'splits' dados.

    Devolve os melhores parâmetros e o study (com o histórico de todos os trials)."""
    task_cfg = config["tasks"][task]
    if not task_cfg["tune"]:          # tuning desligado: ficam os params da config
        return {}, None
    tuning_cfg = config["tuning"]
    space = get_search_space(config, task)
    scorer = get_scorer(task_cfg["metric"])   # ex.: roc_auc | neg_root_mean_squared_error

    def objective(trial):
        params = suggest_params(trial, space)
        candidate = clone(pipeline).set_params(**params)
        return cv_score(candidate, X, y, splits, scorer)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",     # os scorers do sklearn são sempre "maior = melhor"
                                sampler=optuna.samplers.TPESampler(seed=tuning_cfg["seed"]))
    study.optimize(objective, n_trials=tuning_cfg["n_trials"])
    return study.best_params, study