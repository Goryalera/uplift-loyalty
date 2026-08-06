from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_decile_plot(deciles: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(deciles["bin"].astype(str), deciles["uplift"], color="#2f6f73")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Фактический uplift по децилям")
    ax.set_xlabel("Дециль score")
    ax.set_ylabel("Uplift")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_qini_plot(curves: dict[str, pd.DataFrame], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, curve in curves.items():
        ax.plot(curve["fraction"], curve["uplift_gain"], label=name)
    ax.axline((0, 0), slope=0, color="black", linewidth=1, linestyle="--")
    ax.set_title("Qini-кривые")
    ax.set_xlabel("Доля базы")
    ax.set_ylabel("Накопленный uplift gain")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_profit_curve(curve: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(curve["coverage"], curve["profit"], marker="o", color="#7a4eab")
    best = curve.loc[curve["profit"].idxmax()]
    ax.scatter([best["coverage"]], [best["profit"]], color="#b83b5e", zorder=3)
    ax.set_title("Кривая прибыли")
    ax.set_xlabel("Доля охвата")
    ax.set_ylabel("Прибыль")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_policy_comparison(policies: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(policies["policy"], policies["profit"], color="#476f95")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Сравнение политик")
    ax.set_xlabel("Политика")
    ax.set_ylabel("Прибыль")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_sensitivity_heatmap(sensitivity: pd.DataFrame, path: Path) -> None:
    pivot = sensitivity.pivot(index="margin", columns="cost", values="coverage")
    fig, ax = plt.subplots(figsize=(6, 4))
    image = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)), labels=[str(x) for x in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), labels=[str(x) for x in pivot.index])
    ax.set_title("Оптимальный охват: маржа x стоимость")
    ax.set_xlabel("Стоимость")
    ax.set_ylabel("Маржа")
    fig.colorbar(image, ax=ax, label="Охват")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_auc_vs_qini(comparison: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(comparison["auc"], comparison["qini"], color="#2f6f73")
    for _, row in comparison.iterrows():
        ax.annotate(row["model"], (row["auc"], row["qini"]), fontsize=8)
    ax.set_title("AUC против Qini")
    ax.set_xlabel("ROC-AUC target")
    ax.set_ylabel("Qini")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
