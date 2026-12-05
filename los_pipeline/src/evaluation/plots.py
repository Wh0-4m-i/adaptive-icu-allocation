from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np

from src.training.regression_trainer import TrainingHistory


def plot_learning_curves(history: TrainingHistory, output_path: Path) -> None:
    epochs = list(range(1, len(history.epochs) + 1))
    train_losses = [epoch.train.get("loss") for epoch in history.epochs]
    val_losses = [epoch.val.get("loss") for epoch in history.epochs]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Learning Curves")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_parity(y_true, y_pred, out_path, max_axis=None):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    if max_axis is None:
        max_axis = float(np.nanpercentile(np.r_[y_true, y_pred], 99.5))
    plt.figure(figsize=(6,5))
    if len(y_true) > 3000:
        plt.hexbin(y_true, y_pred, gridsize=50, bins='log')
        plt.colorbar(label='log10(count)')
    else:
        plt.scatter(y_true, y_pred, s=12, alpha=0.35)
    lim = (0, max_axis)
    plt.plot(lim, lim, 'r--', linewidth=1)
    plt.xlim(lim); plt.ylim(lim)
    plt.xlabel("True LOS"); plt.ylabel("Predicted LOS"); plt.title("Parity Plot")
    plt.tight_layout(); plt.savefig(out_path); plt.close()



def plot_residual_histogram(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    residuals = y_true - y_pred
    plt.figure(figsize=(8, 5))
    plt.hist(residuals, bins=40, alpha=0.75, color="steelblue")
    plt.axvline(0, color="red", linestyle="--")
    plt.xlabel("Residual (True - Pred)")
    plt.ylabel("Count")
    plt.title("Residual Histogram")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_expert_usage_bar(usage: List[float], output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    indices = np.arange(len(usage))
    plt.bar(indices, usage, color="slateblue", alpha=0.8)
    plt.xlabel("Expert")
    plt.ylabel("Average Gate Probability")
    plt.title("MoE Expert Usage")
    plt.xticks(indices, [f"E{i}" for i in indices])
    plt.grid(True, axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_expert_time_heatmap(time_distribution: np.ndarray, output_path: Path) -> None:
    plt.figure(figsize=(10, 4))
    plt.imshow(time_distribution.T, aspect="auto", cmap="viridis")
    plt.colorbar(label="Gate Probability")
    plt.xlabel("Time Index")
    plt.ylabel("Expert")
    plt.title("Expert Usage Across Time")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_calibration(quantile_levels: np.ndarray, coverage: np.ndarray, output_path: Path) -> None:
    plt.figure(figsize=(5, 5))
    plt.plot(quantile_levels, coverage, marker="o", label="Observed")
    plt.plot([0, 1], [0, 1], "k--", label="Ideal")
    plt.xlabel("Nominal Quantile")
    plt.ylabel("Empirical Coverage")
    plt.title("Quantile Calibration")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
