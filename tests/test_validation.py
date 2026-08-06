import numpy as np
import pandas as pd

from uplift_loyalty.validation import covariate_balance, srm_check


def test_srm_check_passes_for_balanced_split():
    result = srm_check(500, 500)

    assert result.p_value > 0.05
    assert result.passed


def test_srm_check_fails_for_bad_split():
    result = srm_check(900, 100)

    assert result.p_value < 0.05
    assert not result.passed


def test_covariate_balance_handles_numeric_and_categorical_features():
    features = pd.DataFrame(
        {
            "age": [20, 21, 50, 51],
            "gender": ["F", "F", "M", "M"],
        }
    )
    treatment = np.array([0, 0, 1, 1])

    balance = covariate_balance(features, treatment, threshold=0.1)

    assert {"feature", "mean_treatment", "mean_control", "smd", "exceeds_threshold"}.issubset(
        balance.columns
    )
    assert balance["exceeds_threshold"].any()
