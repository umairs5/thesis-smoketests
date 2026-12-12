"""Calibration plots for notebook 01: S_c(x) with error bars, p_c(x), and g_c(x) for all curves."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.compander.curves import Curve  # noqa: E402


def plot_calibration(
    sensitivity: Mapping[str, np.ndarray],
    sensitivity_std: Mapping[str, np.ndarray],
    density: Mapping[str, np.ndarray],
    curves: Mapping[str, Mapping[str, Curve]],  # label -> group -> curve
    path: Path,
) -> None:
    groups = list(density)
    n_bins = len(next(iter(density.values())))
    centers = (np.arange(n_bins) + 0.5) / n_bins
    x = np.linspace(0, 1, 513)
    fig, axes = plt.subplots(3, len(groups), figsize=(4 * len(groups), 10), squeeze=False)
    for j, g in enumerate(groups):
        ax = axes[0, j]
        ax.errorbar(centers, sensitivity[g], yerr=np.nan_to_num(sensitivity_std[g]), fmt=".-", capsize=2)
        ax.set_yscale("log")
        ax.set_title(f"{g}: sensitivity S(x)")
        axes[1, j].bar(centers, density[g], width=1 / n_bins)
        axes[1, j].set_yscale("log")
        axes[1, j].set_title(f"{g}: density p(x)")
        for label, by_group in curves.items():
            axes[2, j].plot(x, by_group[g](x), label=label, lw=2 if label == "proposed" else 1)
        axes[2, j].set_title(f"{g}: companders g(x)")
        axes[2, j].legend(fontsize=7)
        for row in axes[:, j]:
            row.set_xlabel("normalised linear RAW x")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
