from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def _arrays(y, w, scores) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=float)
    w_arr = np.asarray(w, dtype=int)
    score_arr = np.asarray(scores, dtype=float)
    if not (len(y_arr) == len(w_arr) == len(score_arr)):
        raise ValueError("y, w, and scores must have the same length")
    return y_arr, w_arr, score_arr


def _effect(y: np.ndarray, w: np.ndarray) -> float:
    if not ((w == 1).any() and (w == 0).any()):
        raise ValueError("Sample must contain both treatment and control observations")
    return float(y[w == 1].mean() - y[w == 0].mean())


def uplift_at_k(y, w, scores, k: float) -> float:
    y_arr, w_arr, score_arr = _arrays(y, w, scores)
    if not 0 < k <= 1:
        raise ValueError("k must be in (0, 1]")
    n_top = max(1, int(np.ceil(len(y_arr) * k)))
    order = np.argsort(-score_arr, kind="mergesort")[:n_top]
    return _effect(y_arr[order], w_arr[order])


def qini_curve(y, w, scores) -> pd.DataFrame:
    y_arr, w_arr, score_arr = _arrays(y, w, scores)
    order = np.argsort(-score_arr, kind="mergesort")
    y_sorted = y_arr[order]
    w_sorted = w_arr[order]
    treat_count = np.cumsum(w_sorted == 1)
    control_count = np.cumsum(w_sorted == 0)
    treat_resp = np.cumsum(y_sorted * (w_sorted == 1))
    control_resp = np.cumsum(y_sorted * (w_sorted == 0))
    control_scaled = np.divide(
        control_resp * treat_count,
        control_count,
        out=np.zeros_like(treat_resp, dtype=float),
        where=control_count > 0,
    )
    gain = treat_resp - control_scaled
    return pd.DataFrame(
        {
            "fraction": np.arange(1, len(y_arr) + 1) / len(y_arr),
            "uplift_gain": gain / len(y_arr),
        }
    )


def qini_coefficient(y, w, scores) -> float:
    curve = qini_curve(y, w, scores)
    x = np.r_[0.0, curve["fraction"].to_numpy()]
    y_gain = np.r_[0.0, curve["uplift_gain"].to_numpy()]
    random_line = np.linspace(0, y_gain[-1], len(y_gain))
    return float(np.trapezoid(y_gain - random_line, x))


def auuc(y, w, scores) -> float:
    curve = qini_curve(y, w, scores)
    x = np.r_[0.0, curve["fraction"].to_numpy()]
    y_gain = np.r_[0.0, curve["uplift_gain"].to_numpy()]
    return float(np.trapezoid(y_gain, x))


def decile_table(y, w, scores, n_bins: int = 10) -> pd.DataFrame:
    y_arr, w_arr, score_arr = _arrays(y, w, scores)
    order = np.argsort(-score_arr, kind="mergesort")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order))
    bins = np.minimum((ranks * n_bins) // len(ranks), n_bins - 1) + 1
    frame = pd.DataFrame({"bin": bins, "y": y_arr, "w": w_arr})
    rows: list[dict[str, float]] = []
    for bin_id, group in frame.groupby("bin", sort=True):
        treatment = group[group["w"] == 1]["y"]
        control = group[group["w"] == 0]["y"]
        treatment_mean = float(treatment.mean()) if len(treatment) else 0.0
        control_mean = float(control.mean()) if len(control) else 0.0
        rows.append(
            {
                "bin": int(bin_id),
                "n": int(len(group)),
                "n_treatment": int(len(treatment)),
                "n_control": int(len(control)),
                "conversion_treatment": treatment_mean,
                "conversion_control": control_mean,
                "uplift": treatment_mean - control_mean,
            }
        )
    return pd.DataFrame(rows)


def bootstrap_metric(
    y,
    w,
    scores,
    metric_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    y_arr, w_arr, score_arr = _arrays(y, w, scores)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y_arr), len(y_arr))
        try:
            values.append(metric_fn(y_arr[idx], w_arr[idx], score_arr[idx]))
        except ValueError:
            continue
    if not values:
        raise ValueError("No valid bootstrap samples")
    arr = np.asarray(values)
    return {
        "mean": float(arr.mean()),
        "lower": float(np.quantile(arr, 0.025)),
        "upper": float(np.quantile(arr, 0.975)),
    }


def paired_bootstrap_delta(
    y,
    w,
    scores_a,
    scores_b,
    metric_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    y_arr, w_arr, score_a = _arrays(y, w, scores_a)
    _, _, score_b = _arrays(y, w, scores_b)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y_arr), len(y_arr))
        values.append(
            metric_fn(y_arr[idx], w_arr[idx], score_a[idx])
            - metric_fn(y_arr[idx], w_arr[idx], score_b[idx])
        )
    arr = np.asarray(values)
    return {
        "mean": float(arr.mean()),
        "lower": float(np.quantile(arr, 0.025)),
        "upper": float(np.quantile(arr, 0.975)),
    }
