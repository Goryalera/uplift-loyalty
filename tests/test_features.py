import pandas as pd

from uplift_loyalty.data import generate_synthetic_retail
from uplift_loyalty.features import build_feature_mart


def test_build_feature_mart_returns_one_row_per_client():
    data = generate_synthetic_retail(seed=42, n_clients=50)

    mart = build_feature_mart(data, cutoff=pd.Timestamp("2020-02-01"))

    assert mart["client_id"].is_unique
    assert len(mart) == 50
    assert {"recency_days", "frequency_30d", "monetary_30d", "target", "treatment_flag"}.issubset(
        mart.columns
    )


def test_build_feature_mart_is_deterministic():
    data = generate_synthetic_retail(seed=42, n_clients=30)

    first = build_feature_mart(data, cutoff=pd.Timestamp("2020-02-01"))
    second = build_feature_mart(data, cutoff=pd.Timestamp("2020-02-01"))

    pd.testing.assert_frame_equal(first, second)
