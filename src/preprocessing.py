from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (obrigatório para o IterativeImputer)
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import (StandardScaler, RobustScaler, OneHotEncoder,
                                   OrdinalEncoder, TargetEncoder)
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import LocalOutlierFactor



class AnomalyScore(TransformerMixin, BaseEstimator):
    """
    Appends one column, `anomaly_score`, to the preprocessed features: how unusual each row is
    compared with the training rows (higher = more unusual). `method` is "isolation_forest"
    (the score is the theory's s(x), about 0.5 for ordinary rows and close to 1 for anomalies)
    or "lof" (the Local Outlier Factor, about 1 for ordinary rows; `n_neighbors` should be
    larger than the largest group of identical rows). The detector is fitted on the training
    rows only and then scores any rows, so it runs unchanged in CV and on data to predict.
    """

    def __init__(self, method: str = "isolation_forest", n_neighbors: int = 20, random_state=None):
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(random_state=self.random_state)
        elif self.method == "lof":
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(f"Unknown anomaly method: {self.method}. Options: isolation_forest, lof")
        self.detector_.fit(np.asarray(X))                 # without column names: transform may receive plain arrays
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fit_transform(self, X, y=None):
        """Fits on X and scores it. LOF scores its own training rows without counting each row as its own neighbour."""
        self.fit(X)
        if self.method == "lof":
            return np.column_stack([X, -self.detector_.negative_outlier_factor_])
        return self.transform(X)

    def transform(self, X):
        return np.column_stack([X, -self.detector_.score_samples(np.asarray(X))])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")


def build_numeric_imputer(cfg, seed):
    name, params = cfg["name"], cfg.get("params", {})
    if name in ("median", "mean"):
        return SimpleImputer(strategy=name)
    if name == "knn":
        return KNNImputer(**params)
    if name == "iterative":       # "MICE": regressão linear bayesiana por dentro
        return IterativeImputer(random_state=seed, **params)
    if name == "iterative_rf":    # o mesmo, com uma random forest por dentro
        rf = RandomForestRegressor(n_estimators=50, n_jobs=-1, random_state=seed)
        return IterativeImputer(estimator=rf, random_state=seed, **params)
    raise ValueError(f"Unknown numeric imputer: {name}")


def build_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "robust":
        return RobustScaler()
    if name in (None, "none"):
        return "passthrough"
    raise ValueError(f"Unknown scaler: {name}")


def build_categorical_imputer(name):
    # Como na pipeline semanal: só most_frequent ou constant ("Missing")
    if name not in ("most_frequent", "constant"):
        raise ValueError(f"Unknown categorical imputer: {name}")
    return SimpleImputer(strategy=name, fill_value="Missing")


def build_encoder(name, seed, min_frequency=None):
    # Categorias novas no test nunca dão erro
    if name == "onehot":
        return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency, sparse_output=False)
    if name == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, min_frequency=min_frequency)
    if name == "target":
        return TargetEncoder(random_state = seed)   # usa o y no fit; já faz cross-fitting interno
    raise ValueError(f"Unknown encoder: {name}")


def check_feature_lists(X, prep_config):
    # Lição do Adult: uma coluna fora das listas é ignorada em silêncio.
    listed = (set(prep_config["numeric_features"])
              | set(prep_config["categorical_features"])
              | set(prep_config.get("ordinal_features", {})))
    not_listed = [c for c in X.columns if c not in listed]
    missing = [c for c in listed if c not in X.columns]
    if not_listed:
        print(f"Columns not in any feature list (left out of the model): {not_listed}")
    if missing:
        print(f"Columns in the config but not in the data: {missing}")


def build_preprocessor(X, features, prep_config, seed):
    check_feature_lists(X, features)
    numeric = [c for c in features["numeric_features"] if c in X]
    categorical = [c for c in features["categorical_features"] if c in X]
    ordinal = {c: order for c, order in features.get("ordinal_features", {}).items() if c in X}
    
    # Numéricas: com o KNN escala-se primeiro (distâncias); com os outros, imputa-se primeiro
    imputer = build_numeric_imputer(prep_config["numeric_imputer"], seed)
    scaler = build_scaler(prep_config["scaler"])
    if prep_config["numeric_imputer"]["name"] == "knn":
        numeric_steps = [("scale", scaler), ("impute", imputer)]
    else:
        numeric_steps = [("impute", imputer), ("scale", scaler)]

    transformers = [("num", Pipeline(numeric_steps), numeric)]

    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", build_categorical_imputer(prep_config["categorical_imputer"])),
            ("encode", build_encoder(prep_config["encoder"], seed, prep_config.get("min_category_frequency"))),
            ("scale", build_scaler(prep_config["categorical_scaler"])),
        ]), categorical))

    if ordinal:
        # A ordem das categorias vem da config: [baixo, médio, alto]
        transformers.append(("ord", Pipeline([
            ("impute", build_categorical_imputer(prep_config["categorical_imputer"])),
            ("encode", OrdinalEncoder(categories=list(ordinal.values()),
                                      handle_unknown="use_encoded_value", unknown_value=-1)),
            ("scale", build_scaler(prep_config["categorical_scaler"])),
        ]), list(ordinal.keys())))

    return ColumnTransformer(transformers, verbose_feature_names_out=False).set_output(transform="pandas")


