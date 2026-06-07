"""Evaluation metrics and diagnostic artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


@dataclass
class EvaluationResult:
    metrics: dict[str, float]
    artifacts: dict[str, Path] = field(default_factory=dict)


def _ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def _recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    mask = fpr <= target_fpr
    return float(tpr[mask].max()) if mask.any() else 0.0


def evaluate(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    out_dir: Path | None = None,
    prefix: str = "test",
) -> EvaluationResult:
    """Compute fraud-detection metrics and (optionally) plot PR + calibration."""

    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)

    metrics: dict[str, float] = {
        f"{prefix}_pr_auc": float(average_precision_score(y_true, y_score)),
        f"{prefix}_roc_auc": float(roc_auc_score(y_true, y_score)),
        f"{prefix}_ks": _ks_statistic(y_true, y_score),
        f"{prefix}_brier": float(brier_score_loss(y_true, y_score)),
        f"{prefix}_recall_at_1pct_fpr": _recall_at_fpr(y_true, y_score, 0.01),
        f"{prefix}_recall_at_5pct_fpr": _recall_at_fpr(y_true, y_score, 0.05),
        f"{prefix}_positive_rate": float(y_true.mean()),
        f"{prefix}_n": float(len(y_true)),
    }

    artifacts: dict[str, Path] = {}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        artifacts[f"{prefix}_pr_curve"] = _plot_pr_curve(
            y_true, y_score, out_dir / f"{prefix}_pr_curve.png"
        )
        artifacts[f"{prefix}_calibration"] = _plot_calibration(
            y_true, y_score, out_dir / f"{prefix}_calibration.png"
        )

    return EvaluationResult(metrics=metrics, artifacts=artifacts)


def _plot_pr_curve(y_true: np.ndarray, y_score: np.ndarray, path: Path) -> Path:
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _plot_calibration(y_true: np.ndarray, y_score: np.ndarray, path: Path) -> Path:
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(y_score, bins) - 1, 0, len(bins) - 2)
    df = pd.DataFrame({"bin": idx, "y": y_true, "p": y_score})
    grouped = df.groupby("bin").agg(mean_p=("p", "mean"), mean_y=("y", "mean"))
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.plot(grouped["mean_p"], grouped["mean_y"], "o-")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraud rate")
    ax.set_title("Calibration")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def fairness_slice_table(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_score: np.ndarray,
    slice_cols: tuple[str, ...] = ("channel", "state"),
) -> pd.DataFrame:
    """Per-slice mean predicted score and PR-AUC.

    Helps catch the case where overall metrics look healthy but the model is
    systematically over- or under-flagging a subset.
    """

    rows: list[dict[str, Any]] = []
    for col in slice_cols:
        for value, sub in df.groupby(col):
            mask = sub.index.to_numpy()
            y_true_slice = y_true[mask]
            y_score_slice = y_score[mask]
            if y_true_slice.sum() == 0 or y_true_slice.sum() == len(y_true_slice):
                pr_auc = float("nan")
            else:
                pr_auc = float(average_precision_score(y_true_slice, y_score_slice))
            rows.append(
                {
                    "slice_col": col,
                    "slice_value": value,
                    "n": len(sub),
                    "positive_rate": float(y_true_slice.mean()),
                    "mean_score": float(y_score_slice.mean()),
                    "pr_auc": pr_auc,
                }
            )
    return pd.DataFrame(rows)
