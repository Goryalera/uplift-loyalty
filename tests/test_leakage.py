import pandas as pd
import pytest

from uplift_loyalty.data import generate_synthetic_retail
from uplift_loyalty.features import build_feature_mart
from uplift_loyalty.validation import assert_no_future_data


def test_assert_no_future_data_passes_for_cutoff_safe_mart():
    cutoff = pd.Timestamp("2020-02-01")
    data = generate_synthetic_retail(seed=1, n_clients=40)
    mart = build_feature_mart(data, cutoff=cutoff)

    assert_no_future_data(mart, data, cutoff)


def test_assert_no_future_data_identifies_leaky_feature():
    cutoff = pd.Timestamp("2020-02-01")
    data = generate_synthetic_retail(seed=1, n_clients=40)
    mart = build_feature_mart(data, cutoff=cutoff)
    mart["leaky_total"] = data.purchases.groupby("client_id")["purchase_sum"].sum().reindex(
        mart["client_id"]
    ).to_numpy()

    with pytest.raises(AssertionError, match="leaky_total"):
        assert_no_future_data(mart, data, cutoff)
