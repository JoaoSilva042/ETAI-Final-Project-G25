from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (obrigatório para o IterativeImputer)
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import (StandardScaler, RobustScaler, OneHotEncoder,
                                   OrdinalEncoder, TargetEncoder)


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


def build_encoder(name):
    # Categorias novas no test nunca dão erro
    if name == "onehot":
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if name == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if name == "target":
        return TargetEncoder()   # usa o y no fit; já faz cross-fitting interno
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


def build_preprocessor(X, prep_config, seed):
    check_feature_lists(X, prep_config)
    numeric = [c for c in prep_config["numeric_features"] if c in X]
    categorical = [c for c in prep_config["categorical_features"] if c in X]
    ordinal = {c: order for c, order in prep_config.get("ordinal_features", {}).items() if c in X}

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
            ("encode", build_encoder(prep_config["encoder"])),
        ]), categorical))

    if ordinal:
        # A ordem das categorias vem da config: [baixo, médio, alto]
        transformers.append(("ord", Pipeline([
            ("impute", build_categorical_imputer(prep_config["categorical_imputer"])),
            ("encode", OrdinalEncoder(categories=list(ordinal.values()),
                                      handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), list(ordinal.keys())))

    return ColumnTransformer(transformers, verbose_feature_names_out=False).set_output(transform="pandas")