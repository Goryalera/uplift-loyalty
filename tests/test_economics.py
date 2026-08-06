import numpy as np

from uplift_loyalty.economics import (
    compare_policies,
    optimal_threshold,
    profit_curve,
    sensitivity_analysis,
)


def test_optimal_threshold_finds_known_maximum():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    w = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.3, 0.2, 0.1, 0.0])

    curve = profit_curve(y, w, scores, margin=10.0, cost=1.0, n_bins=4)
    optimum = optimal_threshold(curve)

    assert optimum["coverage"] == 0.5
    assert optimum["profit"] == curve["profit"].max()


def test_cost_controls_preferred_coverage():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    w = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.3, 0.2, 0.1, 0.0])

    free = optimal_threshold(profit_curve(y, w, scores, margin=10.0, cost=0.0, n_bins=4))
    expensive = optimal_threshold(profit_curve(y, w, scores, margin=10.0, cost=100.0, n_bins=4))

    assert free["coverage"] == 1.0
    assert expensive["coverage"] == 0.0


def test_compare_policies_returns_required_policy_rows():
    rng = np.random.default_rng(7)
    n = 200
    w = np.tile([0, 1], n // 2)
    y = rng.binomial(1, 0.2 + 0.2 * w, n)
    uplift_scores = rng.normal(size=n)
    propensity_scores = rng.normal(size=n)

    result = compare_policies(y, w, uplift_scores, propensity_scores, margin=10, cost=1)

    assert set(result["policy"]) == {"send_none", "send_all", "random", "propensity", "uplift"}


def test_sensitivity_analysis_returns_margin_cost_grid():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    w = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.3, 0.2, 0.1, 0.0])

    result = sensitivity_analysis(y, w, scores, margin_grid=[5, 10], cost_grid=[0, 1])

    assert len(result) == 4
    assert {"margin", "cost", "coverage", "profit"}.issubset(result.columns)
