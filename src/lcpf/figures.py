"""Visual sanity figures for D2 (what each condition shows the model)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save_image_grid(rows: list[list[np.ndarray]], col_titles: list[str], path: Path, row_titles: list[str] | None = None) -> None:
    """Save rows of RGB uint8 images as one figure (columns = conditions). Images may differ in size."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not rows or any(len(r) != len(col_titles) for r in rows):
        raise ValueError("every row needs one image per column title")
    n_rows, n_cols = len(rows), len(col_titles)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.6 * n_rows), squeeze=False)
    for i, row in enumerate(rows):
        for j, img in enumerate(row):
            ax = axes[i][j]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(col_titles[j], fontsize=10)
            if j == 0 and row_titles:
                ax.set_ylabel(row_titles[i], fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
