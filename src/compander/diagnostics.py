"""Post-hoc diagnostics for notebook 01: where does the proposed curve's high-bit error come from?

Hypothesis under test: bins where the calibration S·p is zero get slope ≈ eps (essentially no
codes). In R and B those are bins the ISP clips after white balance on every calibration image.
A test image with a smaller white-balance gain leaves such pixels unclipped, so they keep an
error that does not shrink with B. (Falsified 2026-12-13: all PASCAL RAW images share one white balance.)

Second hypothesis (attribution): the per-pixel sensitivity treats quantization errors as independent
across pixels. At low B they are correlated (smooth regions round the same way) and the ISP's
downsampling does not average them away; once the step falls below the sensor noise they decorrelate.
Subtractive dither makes the error independent by construction, i.e. puts the instrument in the
high-resolution model's regime.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import stats as sps
from torch import Tensor

from src.common.stats import bootstrap_statistic_ci
from src.compander.curves import SLOPE_EPS, Curve, code_bin_index
from src.compander.quantize import n_levels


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


def octave_regions(n_bins: int) -> list[tuple[int, int]]:
    """Bin ranges [lo, hi) by intensity octave: [0, 1), [1, 2), [2, 4), ..., [n/2, n)."""
    if n_bins < 2 or n_bins & (n_bins - 1):
        raise ValueError(f"n_bins must be a power of two >= 2, got {n_bins}")
    out, lo = [(0, 1)], 1
    while lo < n_bins:
        out.append((lo, 2 * lo))
        lo *= 2
    return out


def region_mask(n_bins: int, lo: int, hi: int) -> np.ndarray:
    if not 0 <= lo < hi <= n_bins:
        raise ValueError(f"need 0 <= lo < hi <= {n_bins}, got [{lo}, {hi})")
    mask = np.zeros(n_bins, dtype=bool)
    mask[lo:hi] = True
    return mask


def region_lut(lut: np.ndarray, level: int, n_bins: int, lo: int, hi: int) -> np.ndarray:
    """Code LUT that quantizes only input codes in bins [lo, hi); every other code decodes exactly."""
    return passthrough_lut(lut, level, n_bins, ~region_mask(n_bins, lo, hi))


def curve_torch(x: Tensor, knots_y: Tensor) -> Tensor:
    """Piecewise-linear g(x) on uniform knots (same as Curve.__call__), elementwise on a tensor."""
    n = knots_y.numel() - 1
    t = x * n
    k = t.floor().clamp(0, n - 1).long()
    return knots_y[k] + (t - k) * (knots_y[k + 1] - knots_y[k])


def curve_inverse_torch(v: Tensor, knots_y: Tensor) -> Tensor:
    """g⁻¹(v) (same as Curve.inverse), elementwise on a tensor. Use float64: floored bins are
    ~1e-10 wide in g, which float32 collapses to zero width. A zero-width segment maps to its left knot."""
    n = knots_y.numel() - 1
    k = (torch.searchsorted(knots_y, v.contiguous(), right=True) - 1).clamp(0, n - 1)
    width = knots_y[k + 1] - knots_y[k]
    frac = torch.where(width > 0, (v - knots_y[k]) / torch.where(width > 0, width, 1.0), 0.0)
    return (k + frac) / n


def subtractive_dither(x: Tensor, curve: Curve, bits: int, generator: torch.Generator) -> Tensor:
    """Subtractively dithered B-bit companded quantization of x in [0, 1] (computed in float64).

    q = round(L·g(x) + u) is still a B-bit code; the decoder subtracts the same u. The error in the
    g domain is uniform on ±1/(2L) and independent of the signal and across pixels.
    """
    knots_y = torch.as_tensor(curve.y, dtype=torch.float64, device=x.device)
    level = n_levels(bits)
    u = (torch.rand(x.shape, generator=generator, device=x.device, dtype=x.dtype) - 0.5).double()
    q = torch.round(level * curve_torch(x.double(), knots_y) + u)
    return curve_inverse_torch(((q - u) / level).clamp(0.0, 1.0), knots_y).to(x.dtype)


def summarize_attribution(
    per_image: dict[str, dict],
    test_results: dict[str, dict],
    predicted: dict[str, float],
    regions: list[tuple[int, int]],
    attribution_curves: list[str],
    dither_curves: list[str],
    bits: list[int],
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict:
    """Aggregate the attribution run.

    per_image[id]: f"region{j}:{curve}@B{b}" and f"dither:{curve}@B{b}" -> [mse, cos].
    test_results[id]: notebook 01's f"{curve}@B{b}" -> [mse, cos] (all regions, no dither).
    predicted: the same keys as per_image's region conditions plus f"{curve}@B{b}" -> D(g).
    """
    ids = sorted(per_image)
    if sorted(test_results) != ids:
        raise KeyError("attribution and test results cover different images")

    def col(source: dict[str, dict], key: str) -> np.ndarray:
        return np.array([source[i][key][0] for i in ids])

    attribution: dict = {}
    for cv in attribution_curves:
        attribution[cv] = {}
        for b in bits:
            rows = []
            for j, (lo, hi) in enumerate(regions):
                key = f"region{j}:{cv}@B{b}"
                m, p = float(col(per_image, key).mean()), predicted[key]
                rows.append({"bins": [lo, hi], "measured": m, "predicted": p, "measured_over_predicted": m / p if p > 0 else None})
            full = float(col(test_results, f"{cv}@B{b}").mean())
            attribution[cv][str(b)] = {"regions": rows, "sum_of_regions_over_full": sum(r["measured"] for r in rows) / full}

    lo_b, hi_b = min(bits), max(bits)
    dither: dict = {}
    for cv in dither_curves:
        dith = {b: col(per_image, f"dither:{cv}@B{b}") for b in bits}
        plain = {b: col(test_results, f"{cv}@B{b}") for b in bits}
        dither[cv] = {
            str(b): {"dithered": float(dith[b].mean()), "undithered": float(plain[b].mean()),
                     "predicted": predicted[f"{cv}@B{b}"], "dithered_over_predicted": float(dith[b].mean()) / predicted[f"{cv}@B{b}"]}
            for b in bits
        }
        per_bit = 1.0 / (hi_b - lo_b)
        dither[cv]["per_bit_factor"] = {
            "dithered": float((dith[lo_b].mean() / dith[hi_b].mean()) ** per_bit),
            "undithered": float((plain[lo_b].mean() / plain[hi_b].mean()) ** per_bit),
            "theory": 4.0,
        }

    def gain(p: np.ndarray, q: np.ndarray) -> dict[str, float]:
        return bootstrap_statistic_ci(
            (p, q), lambda a, c: 1.0 - a.mean(axis=1) / c.mean(axis=1), n_resamples=n_resamples, seed=seed
        ).as_dict()

    others = [cv for cv in dither_curves if cv != "proposed"]
    gains = {
        str(b): {
            base: {
                "dithered": gain(col(per_image, f"dither:proposed@B{b}"), col(per_image, f"dither:{base}@B{b}")),
                "undithered": gain(col(test_results, f"proposed@B{b}"), col(test_results, f"{base}@B{b}")),
                "predicted": 1.0 - predicted[f"proposed@B{b}"] / predicted[f"{base}@B{b}"],
            }
            for base in others
        }
        for b in bits
    } if "proposed" in dither_curves else {}
    return {"n_images": len(ids), "attribution": attribution, "dither": dither, "gain_proposed_vs": gains}
