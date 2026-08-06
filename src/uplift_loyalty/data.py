from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RetailData:
    clients: pd.DataFrame
    purchases: pd.DataFrame
    uplift: pd.DataFrame


def generate_synthetic_retail(seed: int = 42, n_clients: int = 5000) -> RetailData:
    rng = np.random.default_rng(seed)
    client_ids = np.arange(1, n_clients + 1)
    age = rng.integers(18, 80, size=n_clients)
    gender = rng.choice(["F", "M", "U"], size=n_clients, p=[0.48, 0.47, 0.05])
    clients = pd.DataFrame(
        {
            "client_id": client_ids,
            "first_issue_date": pd.Timestamp("2019-01-01")
            + pd.to_timedelta(rng.integers(0, 250, n_clients), unit="D"),
            "first_redeem_date": pd.Timestamp("2019-03-01")
            + pd.to_timedelta(rng.integers(0, 300, n_clients), unit="D"),
            "age": age,
            "gender": gender,
        }
    )

    rows: list[dict[str, object]] = []
    transaction_id = 1
    for client_id in client_ids:
        n_pre = int(rng.poisson(4) + 1)
        n_post = int(rng.poisson(1))
        for _ in range(n_pre):
            rows.append(
                {
                    "client_id": client_id,
                    "transaction_id": transaction_id,
                    "transaction_datetime": pd.Timestamp("2020-01-01")
                    + pd.to_timedelta(int(rng.integers(0, 31)), unit="D"),
                    "store_id": int(rng.integers(1, 20)),
                    "product_id": int(rng.integers(1, 100)),
                    "product_quantity": float(rng.integers(1, 5)),
                    "purchase_sum": float(rng.gamma(2.0, 120.0)),
                    "trn_sum_from_iss": float(rng.gamma(2.0, 110.0)),
                    "trn_sum_from_red": float(rng.gamma(1.0, 5.0)),
                    "regular_points_received": float(rng.gamma(1.0, 2.0)),
                    "express_points_received": float(rng.gamma(0.5, 1.0)),
                    "regular_points_spent": float(rng.gamma(0.5, 1.0)),
                    "express_points_spent": float(rng.gamma(0.2, 1.0)),
                }
            )
            transaction_id += 1
        for _ in range(n_post):
            rows.append(
                {
                    "client_id": client_id,
                    "transaction_id": transaction_id,
                    "transaction_datetime": pd.Timestamp("2020-02-01")
                    + pd.to_timedelta(int(rng.integers(0, 14)), unit="D"),
                    "store_id": int(rng.integers(1, 20)),
                    "product_id": int(rng.integers(1, 100)),
                    "product_quantity": float(rng.integers(1, 5)),
                    "purchase_sum": float(rng.gamma(2.0, 120.0)),
                    "trn_sum_from_iss": float(rng.gamma(2.0, 110.0)),
                    "trn_sum_from_red": float(rng.gamma(1.0, 5.0)),
                    "regular_points_received": float(rng.gamma(1.0, 2.0)),
                    "express_points_received": float(rng.gamma(0.5, 1.0)),
                    "regular_points_spent": float(rng.gamma(0.5, 1.0)),
                    "express_points_spent": float(rng.gamma(0.2, 1.0)),
                }
            )
            transaction_id += 1
    purchases = pd.DataFrame(rows)

    activity = purchases[purchases["transaction_datetime"] < pd.Timestamp("2020-02-01")]
    pre_sum = activity.groupby("client_id")["purchase_sum"].sum().reindex(client_ids, fill_value=0)
    treatment = rng.binomial(1, 0.5, n_clients)
    latent_uplift = (pre_sum.to_numpy() > np.median(pre_sum)) * 0.20
    base_probability = np.clip(0.05 + pre_sum.to_numpy() / (pre_sum.max() + 1) * 0.25, 0.02, 0.60)
    target = rng.binomial(1, np.clip(base_probability + treatment * latent_uplift, 0, 0.95))
    uplift = pd.DataFrame(
        {"client_id": client_ids, "treatment_flag": treatment, "target": target}
    )
    return RetailData(clients=clients, purchases=purchases, uplift=uplift)


def load_criteo_from_kaggle(data_dir: str | Path, dataset: str = "arashnic/uplift-modeling") -> Path:
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    try:
        import kaggle
    except ImportError as exc:
        raise RuntimeError("Install optional dependency `kaggle` and configure Kaggle credentials.") from exc
    kaggle.api.dataset_download_files(dataset, path=data_path, unzip=True)
    return data_path
