from __future__ import annotations

import math

import numpy as np
from scipy import stats


def required_sample_size(
    baseline_profit_per_client: np.ndarray,
    expected_lift: float,
    power: float = 0.80,
    alpha: float = 0.05,
) -> int:
    if expected_lift <= 0:
        raise ValueError("expected_lift must be positive")
    sigma = float(np.std(baseline_profit_per_client, ddof=1))
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    return int(math.ceil(2 * ((z_alpha + z_power) * sigma / expected_lift) ** 2))


def mde(
    n_per_group: int,
    baseline_profit_per_client: np.ndarray,
    power: float = 0.80,
    alpha: float = 0.05,
) -> float:
    if n_per_group <= 0:
        raise ValueError("n_per_group must be positive")
    sigma = float(np.std(baseline_profit_per_client, ddof=1))
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    return float((z_alpha + z_power) * sigma * math.sqrt(2 / n_per_group))
