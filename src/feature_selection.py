import numpy as np
from functools import partial
from sklearn.base import BaseEstimator
from sklearn.feature_selection import (SelectorMixin, SelectKBest, SelectFromModel, RFE,
                                       mutual_info_classif, mutual_info_regression)
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, Lasso, Ridge


def _l1_model(task, strength, seed):
    # Juiz L1: empurra os coeficientes das features inúteis para zero.
    # Classificação: C pequeno = mais forte. Regressão: alpha grande = mais forte.
    if task == "classification":
        return LogisticRegression(l1_ratio=1.0, solver="liblinear", C=strength, random_state=seed)
    return Lasso(alpha=strength, random_state=seed, max_iter=5000)


def _forest(task, seed):
    cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
    return cls(n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=seed)


class VoteSelector(SelectorMixin, BaseEstimator):
    """Três juízes votam em cada feature; fica se tiver pelo menos min_votes votos."""

    def __init__(self, task="classification", min_votes=2, l1_strength=0.01, random_state=None):
        self.task = task
        self.min_votes = min_votes
        self.l1_strength = l1_strength
        self.random_state = random_state

    def fit(self, X, y):
        forest = _forest(self.task, self.random_state).fit(X, y)
        boost_cls = GradientBoostingClassifier if self.task == "classification" else GradientBoostingRegressor
        booster = boost_cls(random_state=self.random_state).fit(X, y)
        l1 = _l1_model(self.task, self.l1_strength, self.random_state).fit(X, y)

        # ravel: a logística dá coef_ com uma linha por classe, o Lasso dá uma lista simples
        l1_coef = np.abs(np.ravel(l1.coef_))

        self.votes_ = (
            (forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
            + (booster.feature_importances_ > booster.feature_importances_.mean()).astype(int)
            + (l1_coef > 1e-8).astype(int)
        )
        self.support_ = self.votes_ >= self.min_votes
        return self

    def _get_support_mask(self):
        return self.support_


def build_selector(sel_config, task, seed):
    """Devolve o passo de seleção escolhido na config, ou None (sem seleção)."""
    name = sel_config.get("method", "none")
    p = sel_config.get("params", {}) or {}

    if name == "none":
        return None
    if name == "vote":
        # C na classificação (pequeno = forte), alpha na regressão (grande = forte)
        default = 0.01 if task == "classification" else 10.0
        return VoteSelector(task=task, min_votes=p.get("min_votes", 2),
                            l1_strength=p.get("l1_strength", default), random_state=seed)
    if name == "kbest":
        # Filter: as k features com mais informação mútua com o target (sem modelo)
        score = mutual_info_classif if task == "classification" else mutual_info_regression
        return SelectKBest(score_func=partial(score, random_state=seed), k=p.get("k", 20))
    if name == "model":
        # Embedded: importância de uma random forest acima do limiar ("mean", "median", "1.5*mean"...)
        return SelectFromModel(_forest(task, seed), threshold=p.get("threshold", "mean"))
    if name == "l1":
        default = 0.01 if task == "classification" else 10.0
        return SelectFromModel(_l1_model(task, p.get("strength", default), seed))
    if name == "rfe":
        # Wrapper barato: remove 'step' features de cada vez pela importância de um modelo linear
        est = (LogisticRegression(max_iter=2000, random_state=seed)
               if task == "classification" else Ridge())
        return RFE(est, n_features_to_select=p.get("n_features", 20), step=p.get("step", 2))
    raise ValueError(f"Unknown feature selection method: {name}")