from __future__ import annotations

import numpy as np
import pandas as pd

from uplift_loyalty.evaluation import decile_table


def profit_curve(y, w, scores, margin: float, cost: float, n_bins: int = 20) -> pd.DataFrame:
    y_arr = np.asarray(y, dtype=float)
    w_arr = np.asarray(w, dtype=int)
    score_arr = np.asarray(scores, dtype=float)
    order = np.argsort(-score_arr, kind="mergesort")
    table = decile_table(y_arr, w_arr, score_arr, n_bins=n_bins)
    rows = [{"coverage": 0.0, "profit": 0.0, "score_threshold": float("inf")}]
    cumulative_n = 0
    total_n = int(table["n"].sum())
    for _, row in table.iterrows():
        cumulative_n += int(row["n"])
        coverage = cumulative_n / total_n
        selected_idx = order[:cumulative_n]
        selected_y = y_arr[selected_idx]
        selected_w = w_arr[selected_idx]
        if (selected_w == 1).any() and (selected_w == 0).any():
            factual_uplift = selected_y[selected_w == 1].mean() - selected_y[selected_w == 0].mean()
        else:
            factual_uplift = 0.0
        factual_gain = float(factual_uplift * cumulative_n)
        profit = factual_gain * margin - cumulative_n * cost
        rows.append(
            {
                "coverage": float(coverage),
                "profit": float(profit),
                "score_threshold": float(row["bin"]),
            }
        )
    return pd.DataFrame(rows)


def optimal_threshold(curve: pd.DataFrame) -> dict[str, float]:
    max_profit = curve["profit"].max()
    idx = curve[curve["profit"] == max_profit]["coverage"].idxmax()
    row = curve.loc[idx]
    return {"coverage": float(row["coverage"]), "profit": float(row["profit"])}


def compare_policies(y, w, uplift_scores, propensity_scores, margin, cost) -> pd.DataFrame:
    y_arr = np.asarray(y)
    rows = [
        {"policy": "send_none", "coverage": 0.0, "profit": 0.0},
        {
            "policy": "send_all",
            "coverage": 1.0,
            "profit": float((y_arr[np.asarray(w) == 1].mean() - y_arr[np.asarray(w) == 0].mean()) * len(y_arr) * margin - len(y_arr) * cost),
        },
    ]
    random_scores = np.random.default_rng(0).normal(size=len(y_arr))
    for policy, scores in [
        ("random", random_scores),
        ("propensity", propensity_scores),
        ("uplift", uplift_scores),
    ]:
        optimum = optimal_threshold(profit_curve(y, w, scores, margin, cost))
        rows.append({"policy": policy, **optimum})
    return pd.DataFrame(rows)


def sensitivity_analysis(y, w, scores, margin_grid: list[float], cost_grid: list[float]) -> pd.DataFrame:
    rows = []
    for margin in margin_grid:
        for cost in cost_grid:
            optimum = optimal_threshold(profit_curve(y, w, scores, margin, cost))
            rows.append({"margin": margin, "cost": cost, **optimum})
    return pd.DataFrame(rows)
