"""Small read-only helpers used by the result notebooks (tables + standard plots)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from oud_utils import MULTICLASS_ORDER, MULTICLASS_SHORT

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = PROJECT_ROOT / "results"
CLASS_SHORT = dict(zip(MULTICLASS_ORDER, MULTICLASS_SHORT))


def results_dir(name: str) -> Path:
    """Return results/<name>, failing with the script that produces it if missing."""
    path = RESULTS_ROOT / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the corresponding script in scripts/ first (see README).")
    return path


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def parse_ci(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """'[0.717, 0.794]' strings -> (lo, hi) float Series."""
    parsed = series.astype(str).str.strip("[]").str.split(",", expand=True).astype(float)
    return parsed[0], parsed[1]


def format_ci(df: pd.DataFrame, metric: str, lo: str, hi: str, digits: int = 3) -> pd.Series:
    return df.apply(lambda r: f"{r[metric]:.{digits}f} [{r[lo]:.{digits}f}, {r[hi]:.{digits}f}]", axis=1)


def metric_ci_plot(df: pd.DataFrame, label_col: str, metric: str, lo: str, hi: str,
                   ax=None, title: str | None = None, color: str = "#4C72B0"):
    """Horizontal point + 95% CI plot, one row per model."""
    data = df.reset_index(drop=True)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 0.35 * len(data) + 1))
    y = np.arange(len(data))[::-1]
    ax.errorbar(data[metric], y, xerr=[data[metric] - data[lo], data[hi] - data[metric]],
                fmt="o", color=color, ecolor=color, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(data[label_col])
    ax.set_xlabel(metric)
    ax.grid(axis="x", alpha=0.3)
    if title:
        ax.set_title(title)
    return ax


def confusion_heatmap(cm_long: pd.DataFrame, ax=None, title: str | None = None):
    """Heatmap of a long-format confusion matrix (true_class, predicted_class, count, row_proportion)."""
    counts = cm_long.pivot(index="true_class", columns="predicted_class", values="count")
    counts = counts.reindex(index=MULTICLASS_ORDER, columns=MULTICLASS_ORDER).fillna(0).astype(int)
    rows = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(rows.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{counts.iat[i, j]}\n{rows.iat[i, j]:.0%}", ha="center", va="center",
                    fontsize=7, color="white" if rows.iat[i, j] > 0.5 else "black")
    labels = [CLASS_SHORT[c] for c in MULTICLASS_ORDER]
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if title:
        ax.set_title(title)
    return ax


def confusion_grid(cm_long: pd.DataFrame, by: str, ncols: int = 3, title_map: dict | None = None):
    groups = list(dict.fromkeys(cm_long[by]))
    nrows = int(np.ceil(len(groups) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), squeeze=False)
    for ax, key in zip(axes.flat, groups):
        confusion_heatmap(cm_long[cm_long[by] == key], ax=ax, title=(title_map or {}).get(key, key))
    for ax in axes.flat[len(groups):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def per_fold_plot(per_fold: pd.DataFrame, label_col: str, metric: str, ax=None, title: str | None = None):
    """Strip plot of per-fold values with the fold mean."""
    labels = list(dict.fromkeys(per_fold[label_col]))
    if ax is None:
        _, ax = plt.subplots(figsize=(1.0 * len(labels) + 2, 3))
    for i, label in enumerate(labels):
        values = per_fold.loc[per_fold[label_col] == label, metric].to_numpy()
        ax.scatter(np.full(len(values), i), values, color="#4C72B0", alpha=0.7, s=18)
        ax.hlines(values.mean(), i - 0.25, i + 0.25, color="black")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(metric)
    ax.grid(axis="y", alpha=0.3)
    if title:
        ax.set_title(title)
    return ax


def show_image(path: Path, width: float = 10):
    """Display a saved PNG figure inline."""
    img = plt.imread(str(path))
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(width, width * h / w))
    ax.imshow(img)
    ax.axis("off")
    plt.show()
