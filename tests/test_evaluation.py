import numpy as np
import pandas as pd
import pytest

from uplift_loyalty.evaluation import (
    auuc,
    decile_table,
    qini_coefficient,
    qini_curve,
    uplift_at_k,
)


def test_uplift_at_k_returns_expected_effect_for_ideal_top_half():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    w = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.3, 0.2, 0.1, 0.0])

    assert uplift_at_k(y, w, scores, 0.5) == pytest.approx(1.0)


def test_qini_is_positive_for_ideal_and_negative_for_reversed_ranking():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    w = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    ideal = np.array([0.9, 0.8, 0.7, 0.6, 0.3, 0.2, 0.1, 0.0])

    assert qini_coefficient(y, w, ideal) > 0
    assert qini_coefficient(y, w, -ideal) < 0


def test_random_qini_is_close_to_zero_on_balanced_synthetic_data():
    rng = np.random.default_rng(42)
    n = 2000
    w = np.tile([0, 1], n // 2)
    y = rng.binomial(1, 0.2, n)
    scores = rng.normal(size=n)

    assert abs(qini_coefficient(y, w, scores)) < 0.05


def test_decile_table_contains_confidence_ready_columns():
    y = np.array([1, 0, 1, 0, 1, 0, 0, 0, 1, 0])
    w = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    scores = np.linspace(1, 0, 10)

    result = decile_table(y, w, scores, n_bins=5)

    assert list(result.columns) == [
        "bin",
        "n",
        "n_treatment",
        "n_control",
        "conversion_treatment",
        "conversion_control",
        "uplift",
    ]
    assert len(result) == 5


def test_metrics_handle_empty_group_with_clear_error():
    with pytest.raises(ValueError, match="both treatment and control"):
        uplift_at_k(np.array([1, 0]), np.array([1, 1]), np.array([0.2, 0.1]), 1.0)


def test_qini_curve_and_auuc_return_finite_values():
    y = pd.Series([1, 1, 0, 0, 0, 0])
    w = pd.Series([1, 1, 0, 0, 1, 0])
    scores = pd.Series([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])

    curve = qini_curve(y, w, scores)

    assert {"fraction", "uplift_gain"}.issubset(curve.columns)
    assert np.isfinite(auuc(y, w, scores))
