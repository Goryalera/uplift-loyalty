from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


class TransformedOutcomeModel:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.model = HistGradientBoostingRegressor(random_state=seed, max_iter=100)

    def fit(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> "TransformedOutcomeModel":
        propensity = float(np.mean(w))
        transformed = y * (w - propensity) / (propensity * (1 - propensity))
        self.columns_ = pd.get_dummies(X).columns
        self.model.fit(pd.get_dummies(X).reindex(columns=self.columns_, fill_value=0), transformed)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        frame = pd.get_dummies(X).reindex(columns=self.columns_, fill_value=0)
        return self.model.predict(frame)
