from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from uplift_loyalty.data import generate_synthetic_retail
from uplift_loyalty.economics import compare_policies, optimal_threshold, profit_curve, sensitivity_analysis
from uplift_loyalty.evaluation import auuc, decile_table, qini_coefficient, qini_curve, uplift_at_k
from uplift_loyalty.features import build_feature_mart
from uplift_loyalty.models import get_model_registry
from uplift_loyalty.plots import (
    save_auc_vs_qini,
    save_decile_plot,
    save_policy_comparison,
    save_profit_curve,
    save_qini_plot,
    save_sensitivity_heatmap,
)
from uplift_loyalty.validation import covariate_balance, srm_check


@dataclass(frozen=True)
class PipelineArtifacts:
    metrics_path: Path
    model_comparison_path: Path
    profit_curve_path: Path


def _feature_columns(mart: pd.DataFrame) -> list[str]:
    blocked = {"client_id", "target", "treatment_flag"}
    return [column for column in mart.columns if column not in blocked]


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| "
        + " | ".join(
            f"{value:.4f}" if isinstance(value, float) else str(value)
            for value in record
        )
        + " |"
        for record in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def _write_markdown_reports(
    reports_dir: Path,
    metrics: dict[str, object],
    comparison: pd.DataFrame,
    policy_comparison: pd.DataFrame,
) -> None:
    best_model = str(metrics["best_model"])
    coverage = float(cast(float, metrics["optimal_coverage"]))
    profit = float(cast(float, metrics["optimal_profit"]))
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "decision_memo.md").write_text(
        "\n".join(
            [
                "# Решение для бизнеса",
                "",
                f"Рекомендуемая политика: отправлять промо верхним {coverage:.1%} клиентов по uplift-score модели `{best_model}`.",
                f"Оценка прибыли на synthetic retail smoke-прогоне: {profit:.2f} условных денежных единиц.",
                "",
                "Это демонстрационный прогон архитектуры. Основной прикладной вывод нужно получать после запуска на Criteo Uplift Modeling из Kaggle.",
                "",
                "Гард-метрики для подтверждающего эксперимента: отписки, отток из loyalty-программы, общая выручка на клиента и общая конверсия.",
            ]
        ),
        encoding="utf-8",
    )
    (reports_dir / "model_card.md").write_text(
        "\n".join(
            [
                "# Model Card",
                "",
                "Данные: synthetic retail generator для CI/smoke и Kaggle Criteo Uplift для основного запуска.",
                "",
                "## Метрики",
                _markdown_table(comparison),
                "",
                "## Политики",
                _markdown_table(policy_comparison),
                "",
                "Ограничение: synthetic режим проверяет воспроизводимость и контракты, но не заменяет реальный causal вывод.",
            ]
        ),
        encoding="utf-8",
    )


def run_synthetic_pipeline(
    results_dir: Path,
    reports_dir: Path,
    seed: int = 42,
    n_clients: int = 5000,
    margin: float = 10.0,
    cost: float = 1.0,
) -> PipelineArtifacts:
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    data = generate_synthetic_retail(seed=seed, n_clients=n_clients)
    mart = build_feature_mart(data, cutoff=pd.Timestamp("2020-02-01"))
    X = mart[_feature_columns(mart)]
    y = mart["target"].to_numpy()
    w = mart["treatment_flag"].to_numpy()
    stratify = pd.Series(y.astype(str) + "_" + w.astype(str))
    train_idx, test_idx = train_test_split(
        np.arange(len(mart)), test_size=0.25, random_state=seed, stratify=stratify
    )

    registry = get_model_registry(required_only=True)
    rows = []
    curves: dict[str, pd.DataFrame] = {}
    predictions: dict[str, np.ndarray] = {}
    for name, model_cls in registry.items():
        model = model_cls(seed=seed)
        model.fit(X.iloc[train_idx], y[train_idx], w[train_idx])
        scores = model.predict_uplift(X.iloc[test_idx])
        predictions[name] = scores
        curves[name] = qini_curve(y[test_idx], w[test_idx], scores)
        auc = roc_auc_score(y[test_idx], scores) if len(np.unique(y[test_idx])) == 2 else 0.5
        rows.append(
            {
                "model": name,
                "qini": qini_coefficient(y[test_idx], w[test_idx], scores),
                "auuc": auuc(y[test_idx], w[test_idx], scores),
                "uplift_at_10": uplift_at_k(y[test_idx], w[test_idx], scores, 0.1),
                "uplift_at_20": uplift_at_k(y[test_idx], w[test_idx], scores, 0.2),
                "auc": float(auc),
            }
        )
    comparison = pd.DataFrame(rows).sort_values("qini", ascending=False).reset_index(drop=True)
    best_model = str(comparison.loc[0, "model"])
    best_scores = predictions[best_model]
    propensity_scores = predictions["propensity"]
    curve = profit_curve(y[test_idx], w[test_idx], best_scores, margin=margin, cost=cost, n_bins=10)
    optimum = optimal_threshold(curve)
    policy_comparison = compare_policies(
        y[test_idx], w[test_idx], best_scores, propensity_scores, margin=margin, cost=cost
    )
    sensitivity = sensitivity_analysis(
        y[test_idx], w[test_idx], best_scores, margin_grid=[5, 10, 15, 20], cost_grid=[0, 1, 2, 5]
    )
    deciles = decile_table(y[test_idx], w[test_idx], best_scores, n_bins=10)
    balance = covariate_balance(X.select_dtypes(exclude=["object"]), w)
    srm = srm_check(int(w.sum()), int((w == 0).sum()))

    metrics: dict[str, object] = {
        "best_model": best_model,
        "optimal_coverage": optimum["coverage"],
        "optimal_profit": optimum["profit"],
        "srm_p_value": srm.p_value,
        "srm_passed": srm.passed,
        "n_clients": int(len(mart)),
    }
    metrics_path = results_dir / "metrics.json"
    model_comparison_path = results_dir / "model_comparison.csv"
    profit_curve_path = results_dir / "profit_curve.csv"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    comparison.to_csv(model_comparison_path, index=False)
    curve.to_csv(profit_curve_path, index=False)
    policy_comparison.to_csv(results_dir / "policy_comparison.csv", index=False)
    sensitivity.to_csv(results_dir / "sensitivity.csv", index=False)
    deciles.to_csv(results_dir / "deciles.csv", index=False)
    balance.to_csv(results_dir / "covariate_balance.csv", index=False)

    save_decile_plot(deciles, figures_dir / "decile_uplift.png")
    save_qini_plot(curves, figures_dir / "qini_curves.png")
    save_profit_curve(curve, figures_dir / "profit_curve.png")
    save_policy_comparison(policy_comparison, figures_dir / "policy_comparison.png")
    save_sensitivity_heatmap(sensitivity, figures_dir / "sensitivity_heatmap.png")
    save_auc_vs_qini(comparison, figures_dir / "auc_vs_qini.png")
    _write_markdown_reports(reports_dir, metrics, comparison, policy_comparison)

    return PipelineArtifacts(
        metrics_path=metrics_path,
        model_comparison_path=model_comparison_path,
        profit_curve_path=profit_curve_path,
    )
