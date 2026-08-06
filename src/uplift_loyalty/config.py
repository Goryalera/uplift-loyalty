from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class DataConfig(BaseModel):
    dataset: str = "synthetic_retail"
    seed: int = 42
    sample_size: int = 5000
    cutoff: str = "2020-02-01"
    data_dir: Path = Path("data")
    results_dir: Path = Path("results")
    kaggle_dataset: str = "arashnic/uplift-modeling"


class FeatureConfig(BaseModel):
    rfm_windows_days: list[int] = [7, 30, 90]
    include_demographics: bool = True
    include_basket: bool = True
    include_loyalty: bool = True


class ModelConfig(BaseModel):
    seed: int = 42
    test_size: float = 0.25
    n_bootstrap: int = 200
    models: list[str] = [
        "random",
        "propensity",
        "s_learner",
        "t_learner",
        "x_learner",
        "transformed_outcome",
    ]


class EconomicsConfig(BaseModel):
    margin: float = 10.0
    communication_cost: float = 1.0
    margin_grid: list[float] = [5.0, 10.0, 15.0, 20.0]
    cost_grid: list[float] = [0.0, 0.5, 1.0, 2.0, 5.0]


def load_config(path: str | Path, model: type[T]) -> T:
    with Path(path).open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    return model.model_validate(payload)
