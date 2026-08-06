from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


class RandomTargetingModel:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> "RandomTargetingModel":
        del X, y, w
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        return np.random.default_rng(self.seed).normal(size=len(X))


class PropensityTargetingModel:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.model = HistGradientBoostingClassifier(random_state=seed, max_iter=100)

    def fit(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> "PropensityTargetingModel":
        del w
        self.model.fit(pd.get_dummies(X), y)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(pd.get_dummies(X))[:, 1]
