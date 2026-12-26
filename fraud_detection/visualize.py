"""Charts for the dataset and the model."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter
from sklearn.metrics import precision_recall_curve

from fraud_detection.model import Evaluation

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _axes(title: str, xlabel: str, ylabel: str, grid: str = "both", height: float = 4):
    figure, ax = plt.subplots(figsize=(7, height), layout="constrained")
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(which="both", colors=MUTED, length=0)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    return figure, ax


def _finish(figure, output_path: str | None) -> None:
    if output_path is None:
        plt.show()
    else:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=150)
        print(f"Saved chart: {output_path}")
    plt.close(figure)


def plot_class_balance(df: pd.DataFrame, output_path: str | None = None) -> None:
    """Show how many transactions are legitimate and fraudulent."""
    counts = df["isFraud"].value_counts().reindex([0, 1], fill_value=0)
    figure, ax = _axes("Transactions by class", "Transactions", "", grid="x", height=2.2)
    bars = ax.barh(["Legitimate", "Fraud"], counts, color=BLUE, height=0.45)
    ax.bar_label(bars, labels=[f"{c:,} ({c / len(df):.1%})" for c in counts], padding=6, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, counts.max() * 1.25)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    _finish(figure, output_path)


def plot_amount_distribution(df: pd.DataFrame, output_path: str | None = None) -> None:
    """Compare transaction sizes for each class, as a share of that class."""
    amounts = df["amount"].where(df["amount"] > 0)
    bins = np.geomspace(amounts.min(), amounts.max(), 31)
    figure, ax = _axes("Transaction amounts by class", "Amount (log scale)", "Share of class")
    for label, value, color in (("Legitimate", 0, BLUE), ("Fraud", 1, ORANGE)):
        group = amounts[df["isFraud"] == value].dropna()
        if len(group):
            ax.hist(group, bins=bins, weights=np.full(len(group), 1 / len(group)),
                    histtype="step", linewidth=2, color=color, label=label)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(frameon=False, labelcolor=INK, loc="upper left")
    _finish(figure, output_path)


def plot_precision_recall(evaluation: Evaluation, output_path: str | None = None) -> None:
    """Compare the model with ranking by amount, on held-out transactions."""
    figure, ax = _axes("Precision and recall on held-out transactions",
                       "Recall (share of fraud caught)", "Precision (share of alerts that are fraud)")
    curves = (
        (f"Model (PR-AUC {evaluation.pr_auc:.2f})", evaluation.scores, BLUE),
        (f"Largest amounts first (PR-AUC {evaluation.amount_only_pr_auc:.2f})", evaluation.amounts, ORANGE),
    )
    for label, scores, color in curves:
        precision, recall, _ = precision_recall_curve(evaluation.y_true, scores)
        ax.step(recall, precision, where="post", linewidth=2, color=color, label=label)
    ax.plot(evaluation.recall, evaluation.precision, "o", markersize=9, color=BLUE,
            markeredgecolor="white", markeredgewidth=2, label="Cutoff used by predict", zorder=3)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    figure.legend(frameon=False, labelcolor=INK, loc="outside lower center", ncols=3, fontsize=9)
    _finish(figure, output_path)
