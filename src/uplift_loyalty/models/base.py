from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class UpliftModel(Protocol):
    seed: int

    def fit(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> "UpliftModel":
        ...

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        ...


class OptionalDependencyMissing(RuntimeError):
    pass
