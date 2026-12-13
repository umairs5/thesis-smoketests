"""Post-hoc diagnostics for notebook 01: where does the proposed curve's high-bit error come from?

Hypothesis under test: bins where the calibration S·p is zero get slope ≈ eps (essentially no
codes). In R and B those are bins the ISP clips after white balance on every calibration image.
A test image with a smaller white-balance gain leaves such pixels unclipped, so they keep an
error that does not shrink with B.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sps

from src.compander.curves import SLOPE_EPS, code_bin_index


def floored_bins(raw_slopes: np.ndarray, eps: float = SLOPE_EPS) -> np.ndarray:
    """Bins whose slope `curve_from_slopes` raises to the eps floor (they get ~no codes)."""
    s = np.asarray(raw_slopes, dtype=np.float64)
    if s.ndim != 1 or s.sum() <= 0:
        raise ValueError("raw slopes must be 1-D with a positive sum")
    return s / s.mean() <= eps


def proposed_floored_bins(sensitivity: np.ndarray, density: np.ndarray, eps: float = SLOPE_EPS) -> np.ndarray:
    return floored_bins(np.cbrt(np.asarray(sensitivity, dtype=np.float64) * np.asarray(density, dtype=np.float64)), eps)


def passthrough_lut(lut: np.ndarray, level: int, n_bins: int, floored: np.ndarray) -> np.ndarray:
    """Copy of a code LUT in which input codes that fall in floored bins decode exactly (x = code / level)."""
    if lut.shape != (level + 1,):
        raise ValueError(f"lut must have shape ({level + 1},), got {lut.shape}")
    codes = np.arange(level + 1)
    mask = floored[code_bin_index(codes, level, n_bins)]
    out = lut.copy()
    out[mask] = (codes[mask] / level).astype(lut.dtype)
    return out


def unclipped_floored_share(codes: np.ndarray, level: int, n_bins: int, floored: np.ndarray, gain: float) -> float:
    """Fraction of pixels that fall in floored bins and that the ISP does not clip (x · gain < 1)."""
    c = np.asarray(codes, dtype=np.int64)
    in_floor = floored[code_bin_index(c, level, n_bins)]
    return float(np.mean(in_floor & (c / level * gain < 1.0)))


def summarize_diagnostics(
    per_image: dict[str, dict], test_results: dict[str, dict], bits: list[int]
) -> dict:
    """Aggregate per-image diagnostics with notebook 01's per-image test errors (same image ids).

    per_image[id] = {"wb": [r, g, b], "unclipped_floored_share": {plane: frac}, "proposed_passthrough@B{b}": [mse, cos]}
    test_results[id][f"{curve}@B{b}"] = [mse, cos] (notebook 01, stage 5).
    """
    ids = sorted(per_image)
    if sorted(test_results) != ids:
        raise KeyError("diagnostics and test results cover different images")

    def col(source: dict[str, dict], key: str) -> np.ndarray:
        return np.array([source[i][key][0] for i in ids])

    mean_mse = {
        str(b): {
            "proposed": float(col(test_results, f"proposed@B{b}").mean()),
            "proposed_passthrough": float(col(per_image, f"proposed_passthrough@B{b}").mean()),
            "log": float(col(test_results, f"log@B{b}").mean()),
            "gamma": float(col(test_results, f"gamma@B{b}").mean()),
        }
        for b in bits
    }
    top = max(bits)
    share = np.array([sum(per_image[i]["unclipped_floored_share"].values()) for i in ids])
    excess = col(test_results, f"proposed@B{top}") - col(test_results, f"log@B{top}")
    proposed_top = col(test_results, f"proposed@B{top}")
    affected = share > 0
    wb = np.array([per_image[i]["wb"] for i in ids])
    return {
        "n_images": len(ids),
        "mean_feature_mse": mean_mse,
        "n_images_with_unclipped_floored_pixels":int(affected.sum()),
        f"fraction_of_proposed_mse_b{top}_from_those_images": float(proposed_top[affected].sum() / proposed_top.sum()),
        f"mean_proposed_minus_log_b{top}": {
            "with_unclipped_floored_pixels": float(excess[affected].mean()) if affected.any() else None,
            "without": float(excess[~affected].mean()) if (~affected).any() else None,
        },
        f"spearman_share_vs_proposed_minus_log_b{top}": (
            float(sps.spearmanr(share, excess).statistic) if 0 < affected.sum() < len(ids) else None
        ),
        "wb_gain_quantiles_r_b": {
            q: [float(np.quantile(wb[:, 0], v)), float(np.quantile(wb[:, 2], v))]
            for q, v in (("min", 0.0), ("median", 0.5), ("max", 1.0))
        },
    }
