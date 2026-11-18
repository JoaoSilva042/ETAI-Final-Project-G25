
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


_CLASSIFIERS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
}

_REGRESSORS = {
    "dummy": DummyRegressor,
    "linear_regression": LinearRegression,
    "ridge": Ridge,
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
}


def build_model(model_config: dict, task: str):
    if task == "classification":
        models = _CLASSIFIERS
    elif task == "regression":
        models = _REGRESSORS
    else:
        raise ValueError(f"Unknown task: {task}. Expected 'classification' or 'regression'.")

    model_type = model_config["type"]
    if model_type not in models:
        raise ValueError(f"Unknown {task} model: {model_type}. Options: {list(models)}")

    return models[model_type](**(model_config.get("params") or {}))


def build_pipeline(model_config: dict, task: str) -> Pipeline:
    return Pipeline([("model", build_model(model_config, task))])
