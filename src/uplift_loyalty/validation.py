from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from uplift_loyalty.data import RetailData
from uplift_loyalty.features import build_feature_mart


@dataclass(frozen=True)
class SRMResult:
    statistic: float
    p_value: float
    passed: bool


def srm_check(n_treat: int, n_control: int, expected_share: float = 0.5) -> SRMResult:
    total = n_treat + n_control
    expected = np.array([total * expected_share, total * (1 - expected_share)])
    observed = np.array([n_treat, n_control])
    statistic, p_value = stats.chisquare(observed, expected)
    return SRMResult(float(statistic), float(p_value), bool(p_value >= 0.05))


def _smd(a: pd.Series, b: pd.Series) -> float:
    var = (a.var(ddof=1) + b.var(ddof=1)) / 2
    if pd.isna(var) or var == 0:
        return 0.0
    return float((a.mean() - b.mean()) / np.sqrt(var))


def covariate_balance(
    features: pd.DataFrame, treatment: np.ndarray, threshold: float = 0.1
) -> pd.DataFrame:
    treatment_series = pd.Series(treatment, index=features.index).astype(bool)
    rows: list[dict[str, object]] = []
    for column in features.columns:
        series = features[column]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            treat = pd.to_numeric(series[treatment_series])
            control = pd.to_numeric(series[~treatment_series])
            smd = _smd(treat, control)
            rows.append(
                {
                    "feature": column,
                    "mean_treatment": float(treat.mean()),
                    "mean_control": float(control.mean()),
                    "smd": smd,
                    "exceeds_threshold": abs(smd) > threshold,
                }
            )
        else:
            dummies = pd.get_dummies(series, prefix=column, dtype=float)
            rows.extend(covariate_balance(dummies, treatment, threshold).to_dict("records"))
    return pd.DataFrame(rows)


def assert_no_future_data(mart: pd.DataFrame, data: RetailData, cutoff: pd.Timestamp) -> None:
    safe_data = RetailData(
        clients=data.clients,
        purchases=data.purchases[data.purchases["transaction_datetime"] < cutoff],
        uplift=data.uplift,
    )
    safe_mart = build_feature_mart(safe_data, cutoff=cutoff)
    common_columns = [column for column in mart.columns if column in safe_mart.columns]
    left = mart.sort_values("client_id")[common_columns].reset_index(drop=True)
    right = safe_mart.sort_values("client_id")[common_columns].reset_index(drop=True)
    different = [
        column for column in common_columns if not left[column].equals(right[column])
    ]
    extra_numeric = [
        column
        for column in mart.columns
        if column not in safe_mart.columns and pd.api.types.is_numeric_dtype(mart[column])
    ]
    if different or extra_numeric:
        bad = ", ".join(different + extra_numeric)
        raise AssertionError(f"Future data leakage detected in columns: {bad}")
