from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


def _prepare(X: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(X).astype(float)


class SLearner:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.model = HistGradientBoostingClassifier(random_state=seed, max_iter=100)

    def fit(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> "SLearner":
        frame = _prepare(X).copy()
        frame["treatment_flag"] = w
        self.columns_ = frame.columns
        self.model.fit(frame, y)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        base = _prepare(X).reindex(columns=self.columns_.drop("treatment_flag"), fill_value=0)
        treat = base.copy()
        control = base.copy()
        treat["treatment_flag"] = 1
        control["treatment_flag"] = 0
        return self.model.predict_proba(treat[self.columns_])[:, 1] - self.model.predict_proba(
            control[self.columns_]
        )[:, 1]


class TLearner:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.treat_model = HistGradientBoostingClassifier(random_state=seed, max_iter=100)
        self.control_model = HistGradientBoostingClassifier(random_state=seed + 1, max_iter=100)

    def fit(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> "TLearner":
        frame = _prepare(X)
        self.columns_ = frame.columns
        self.treat_model.fit(frame[w == 1], y[w == 1])
        self.control_model.fit(frame[w == 0], y[w == 0])
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        frame = _prepare(X).reindex(columns=self.columns_, fill_value=0)
        return self.treat_model.predict_proba(frame)[:, 1] - self.control_model.predict_proba(frame)[:, 1]


class XLearner:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.t_learner = TLearner(seed=seed)
        self.effect_t = HistGradientBoostingRegressor(random_state=seed, max_iter=100)
        self.effect_c = HistGradientBoostingRegressor(random_state=seed + 1, max_iter=100)

    def fit(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> "XLearner":
        frame = _prepare(X)
        self.columns_ = frame.columns
        self.t_learner.fit(X, y, w)
        mu1 = self.t_learner.treat_model.predict_proba(frame)[:, 1]
        mu0 = self.t_learner.control_model.predict_proba(frame)[:, 1]
        self.effect_t.fit(frame[w == 1], y[w == 1] - mu0[w == 1])
        self.effect_c.fit(frame[w == 0], mu1[w == 0] - y[w == 0])
        self.propensity_ = float(np.mean(w))
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        frame = _prepare(X).reindex(columns=self.columns_, fill_value=0)
        return self.propensity_ * self.effect_c.predict(frame) + (1 - self.propensity_) * self.effect_t.predict(frame)
