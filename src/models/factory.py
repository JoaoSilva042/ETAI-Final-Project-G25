import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.preprocessing import build_preprocessor, AnomalyScore
from src.feature_selection import build_selector


# --- modelos "compostos", reaproveitados da pipeline semanal ---

def adaboost_classifier(max_depth=1, **params):
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


def adaboost_regressor(max_depth=3, **params):
    return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=max_depth), **params)


def oblique_random_forest(n_estimators=100, n_components=10, density="auto",
                          random_state=None, n_jobs=None, **tree_params):
    
    tree_params.setdefault("max_features", "sqrt")
    oblique_tree = Pipeline([
        ("project", SparseRandomProjection(n_components=n_components, density=density,
                                           random_state=random_state)),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])
    return BaggingClassifier(estimator=oblique_tree, n_estimators=n_estimators,
                             random_state=random_state, n_jobs=n_jobs)


_CLASSIFIERS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": oblique_random_forest,
    "adaboost": adaboost_classifier,
    "xgboost": XGBClassifier,
}

_HAS_SEED = {
    "random_forest",
    "oblique_random_forest",
    "adaboost",
    "xgboost",
}

_REGRESSORS = {
    "dummy": DummyRegressor,
    "ridge": Ridge,
    "random_forest": RandomForestRegressor,
    "adaboost": adaboost_regressor,
    "xgboost": XGBRegressor,
}


def build_model(model_config, task, seed):
    models = {"classification": _CLASSIFIERS, "regression": _REGRESSORS}.get(task)
    if models is None:
        raise ValueError(f"Unknown task: {task}. Expected 'classification' or 'regression'.")

    model_type = model_config["type"]
    if model_type not in models:
        raise ValueError(f"Unknown {task} model: {model_type}. Options: {list(models)}")
    
    
    params = dict(model_config.get("params") or {})

    if model_type in _HAS_SEED:
        params["random_state"] = seed 
    
    
 
    model = models[model_type](**params)

    # Regressão com log: o modelo aprende log(1 + gasto) e a previsão volta a euros sozinha
    if task == "regression" and model_config.get("log_target", False):
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return model


def build_pipeline(X, config, task, seed):
    """preprocessing -> anomalias (opcional) -> seleção (opcional) -> modelo, tudo treinado por fold."""
    task_cfg = config["tasks"][task]
    steps = [("prep", build_preprocessor(X, config["preprocessing"], task_cfg["preprocessing"], seed))]

    anomaly_cfg = task_cfg["anomaly"]
    if anomaly_cfg["enabled"]:
        steps.append(("anomaly", AnomalyScore(method=anomaly_cfg["method"],
                                              n_neighbors=anomaly_cfg["n_neighbors"],
                                              random_state=seed)))

    sel_cfg = task_cfg["feature_selection"]
    if sel_cfg["enabled"]:
        steps.append(("select", build_selector(sel_cfg, task, seed)))

    steps.append(("model", build_model(task_cfg["model"], task, seed)))
    return Pipeline(steps)