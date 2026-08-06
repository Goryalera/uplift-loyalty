import numpy as np

from uplift_loyalty.experiment_design import mde, required_sample_size


def test_required_sample_size_decreases_for_larger_effect():
    rng = np.random.default_rng(4)
    baseline = rng.gamma(shape=2.0, scale=3.0, size=1000)

    small_effect = required_sample_size(baseline, expected_lift=0.5)
    large_effect = required_sample_size(baseline, expected_lift=1.0)

    assert large_effect < small_effect


def test_mde_decreases_for_larger_sample():
    rng = np.random.default_rng(4)
    baseline = rng.gamma(shape=2.0, scale=3.0, size=1000)

    assert mde(2000, baseline) < mde(500, baseline)
