from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from uplift_loyalty.data import RetailData


def build_feature_mart(
    data: RetailData,
    cutoff: pd.Timestamp,
    sql_dir: Path | None = None,
) -> pd.DataFrame:
    del sql_dir
    clients = data.clients.copy()
    purchases = data.purchases[data.purchases["transaction_datetime"] < cutoff].copy()
    purchases["transaction_datetime"] = pd.to_datetime(purchases["transaction_datetime"])
    purchases["days_before_cutoff"] = (cutoff - purchases["transaction_datetime"]).dt.days

    grouped = purchases.groupby("client_id", sort=True)
    agg = grouped.agg(
        last_purchase=("transaction_datetime", "max"),
        frequency_30d=("transaction_id", "nunique"),
        monetary_30d=("purchase_sum", "sum"),
        avg_basket=("purchase_sum", "mean"),
        total_quantity=("product_quantity", "sum"),
        bonus_received=("regular_points_received", "sum"),
        bonus_spent=("regular_points_spent", "sum"),
        n_stores=("store_id", "nunique"),
    )
    agg["recency_days"] = (cutoff - agg["last_purchase"]).dt.days
    agg = agg.drop(columns=["last_purchase"])

    mart = clients[["client_id", "age", "gender"]].merge(
        agg.reset_index(), on="client_id", how="left"
    )
    numeric = mart.select_dtypes(include=[np.number]).columns.difference(["client_id"])
    mart[numeric] = mart[numeric].fillna(0)
    mart["gender"] = mart["gender"].fillna("U")
    mart["age_is_valid"] = mart["age"].between(18, 100)
    mart["age"] = mart["age"].where(mart["age_is_valid"], mart["age"].median())
    mart = mart.merge(data.uplift, on="client_id", how="inner")
    return mart.sort_values("client_id").reset_index(drop=True)
