"""Curve sets, quantization LUTs, feature errors and the D1 analysis (pure numpy/torch)."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats as sps
from torch import Tensor

from src.common.stats import bootstrap_ci, bootstrap_statistic_ci
from src.compander.channels import CHANNELS, channel_groups, expand_to_channels
from src.compander.curves import (
    GAMMAS,
    LOG_MUS,
    Curve,
    density_only_curve,
    gamma_curve,
    linear_curve,
    log_curve,
    proposed_curve,
)
from src.compander.quantize import decode, encode, n_levels, predicted_distortion

GroupCurves = dict[str, Curve]  # curve group ("R", "G", "B" or "R", "G1", "G2", "B") -> curve


def candidate_name(curve: Curve) -> str:
    if curve.name == "log":
        return f"log_mu{curve.params['mu']:g}"
    if curve.name == "gamma":
        return f"gamma_{curve.params['gamma']:.4f}"
    return curve.name


def build_curve_sets(
    sensitivity: Mapping[str, np.ndarray], density: Mapping[str, np.ndarray], n_bins: int
) -> dict[str, GroupCurves]:
    """All curves: linear, every log μ, every γ (shared by all groups), density-only and
    proposed (per group, from that group's p and S)."""
    groups = list(density)
    shared = [linear_curve(n_bins), *(log_curve(mu, n_bins) for mu in LOG_MUS), *(gamma_curve(g, n_bins) for g in GAMMAS)]
    sets = {candidate_name(c): {g: c for g in groups} for c in shared}
    sets["density_only"] = {g: density_only_curve(density[g]) for g in groups}
    sets["proposed"] = {g: proposed_curve(sensitivity[g], density[g]) for g in groups}
    return sets


def code_lut(curve: Curve, bits: int, level: int) -> np.ndarray:
    """x̂ for every input code 0..level (x = code / level): decode(encode(x))."""
    x = np.arange(level + 1) / level
    return decode(encode(x, curve, bits), curve, bits).astype(np.float32)


def centroid_code_lut(curve: Curve, bits: int, level: int, code_counts: np.ndarray) -> np.ndarray:
    """Centroid decoder as a code LUT, from a calibration histogram over input codes.

    Output codes with no calibration pixels decode with g⁻¹ (the default decoder).
    """
    if code_counts.shape != (level + 1,):
        raise ValueError(f"code_counts must have shape ({level + 1},), got {code_counts.shape}")
    x = np.arange(level + 1) / level
    q = encode(x, curve, bits)
    size = n_levels(bits) + 1
    weight = code_counts.astype(np.float64)
    cnt = np.bincount(q, weights=weight, minlength=size)
    sums = np.bincount(q, weights=weight * x, minlength=size)
    out_lut = decode(np.arange(size), curve, bits)
    out_lut[cnt > 0] = sums[cnt > 0] / cnt[cnt > 0]
    return out_lut[q].astype(np.float32)


def plane_luts(
    curves: GroupCurves,
    bits: int,
    levels: tuple[int, ...],
    share_green: bool,
    code_counts: Mapping[str, np.ndarray] | None = None,
) -> list[np.ndarray]:
    """One LUT per plane (order CHANNELS); centroid decoder if per-plane code counts are given."""
    per_plane = expand_to_channels(curves, share_green)
    luts = []
    for i, name in enumerate(CHANNELS):
        if code_counts is None:
            luts.append(code_lut(per_plane[name], bits, levels[i]))
        else:
            luts.append(centroid_code_lut(per_plane[name], bits, levels[i], code_counts[name]))
    return luts


def apply_luts(codes: Tensor, luts: list[np.ndarray]) -> Tensor:
    """(4, h, w) integer codes -> (4, h, w) float32 reconstructions."""
    return torch.stack(
        [torch.as_tensor(lut, device=codes.device)[codes[i]] for i, lut in enumerate(luts)]
    )


def predicted_total_distortion(
    curves: GroupCurves,
    sensitivity: Mapping[str, np.ndarray],
    density: Mapping[str, np.ndarray],
    bits: int,
    share_green: bool,
) -> float:
    """Mean over the 4 planes of D(g) (each plane holds the same number of pixels)."""
    total = 0.0
    for group, idx in channel_groups(share_green).items():
        total += len(idx) * predicted_distortion(curves[group], sensitivity[group], density[group], bits)
    return total / 4.0


def feature_errors(reference: Tensor, test: Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per-image feature MSE and cosine error (1 − mean token cosine) vs the reference."""
    ref = reference.float().expand_as(test)
    t = test.float()
    mse = (t - ref).pow(2).flatten(1).mean(dim=1)
    cos = F.cosine_similarity(t, ref, dim=-1)
    if cos.dim() > 1:
        cos = cos.flatten(1).mean(dim=1)
    return mse.cpu().numpy(), (1.0 - cos).cpu().numpy()


def curve_l1(a: Curve, b: Curve, n_samples: int = 4097) -> float:
    """∫|g_a − g_b| dx on [0, 1]."""
    x = np.linspace(0.0, 1.0, n_samples)
    return float(np.trapezoid(np.abs(a(x) - b(x)), x))


def _ols_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares slope of each row of y (B, k) against x (k,)."""
    xc = x - x.mean()
    return ((y - y.mean(axis=-1, keepdims=True)) * xc).sum(axis=-1) / (xc * xc).sum()


def d1_metrics(
    results: Mapping[str, Mapping[str, list[float]]],
    bits: list[int],
    predicted: Mapping[str, float],
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict:
    """D1 analysis from per-image test errors.

    results[image_id][f"{curve}@B{b}"] = [feature_mse, cosine_error] for curve in
    {linear, log, gamma, density_only, proposed}; log/gamma are the calibration-selected ones.
    predicted[f"{curve}@B{b}"] = predicted D(g) for the same conditions.
    """
    image_ids = sorted(results)
    conditions = sorted(next(iter(results.values())))
    mse = {c: np.array([results[i][c][0] for i in image_ids]) for c in conditions}
    cos = {c: np.array([results[i][c][1] for i in image_ids]) for c in conditions}
    curves = sorted({c.split("@")[0] for c in conditions})

    def ci(values: np.ndarray) -> dict[str, float]:
        return bootstrap_ci(values, n_resamples=n_resamples, seed=seed).as_dict()

    out: dict = {
        "n_images": len(image_ids),
        "feature_mse": {cv: {str(b): ci(mse[f"{cv}@B{b}"]) for b in bits} for cv in curves},
        "cosine_error": {cv: {str(b): ci(cos[f"{cv}@B{b}"]) for b in bits} for cv in curves},
    }

    def gain(proposed: str, baseline: str) -> dict[str, float]:
        return bootstrap_statistic_ci(
            (mse[proposed], mse[baseline]),
            lambda p, q: 1.0 - p.mean(axis=1) / q.mean(axis=1),
            n_resamples=n_resamples,
            seed=seed,
        ).as_dict()

    best_baseline = min(("log", "gamma"), key=lambda cv: mse[f"{cv}@B4"].mean())
    out["best_log_gamma_at_b4"] = best_baseline
    out["gain_b4_vs_best_log_gamma"] = gain("proposed@B4", f"{best_baseline}@B4")
    out["gain_b4_vs_density_only"] = gain("proposed@B4", "density_only@B4")

    b = np.array(bits, dtype=np.float64)
    prop = np.stack([mse[f"proposed@B{k}"] for k in bits], axis=1)  # (n_images, n_bits)
    slope = bootstrap_statistic_ci(
        (prop,), lambda m: _ols_slopes(b, np.log2(m.mean(axis=1))), n_resamples=n_resamples, seed=seed
    )

    def ratio(lo: int, hi: int) -> dict[str, float]:
        return bootstrap_statistic_ci(
            (mse[f"proposed@B{lo}"], mse[f"proposed@B{hi}"]),
            lambda p, q: p.mean(axis=1) / q.mean(axis=1),
            n_resamples=n_resamples,
            seed=seed,
        ).as_dict()

    measured = np.array([mse[c].mean() for c in conditions])
    pred = np.array([predicted[c] for c in conditions])
    out["theory"] = {
        "log2_slope_proposed": slope.as_dict(),
        "mse_ratio_3_4": ratio(3, 4),
        "mse_ratio_4_5": ratio(4, 5),
        "pearson_predicted_vs_measured": float(sps.pearsonr(pred, measured).statistic),
        "pearson_log10_predicted_vs_measured": float(sps.pearsonr(np.log10(pred), np.log10(measured)).statistic),
        "n_points": len(conditions),
    }
    return out
