"""Per-image steps of notebook 01. The encoder is injected so CPU tests can use a tiny model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
import torch
from torch import Tensor

from src.compander.channels import CHANNELS, channel_groups
from src.compander.curves import code_bin_index, density_from_counts
from src.compander.evaluate import apply_luts, feature_errors
from src.compander.isp import isp_dinov2
from src.compander.records import ImageRecord, central_square, code_indices
from src.compander.sensitivity import aggregate_sensitivity, binned_counts, binned_sums, hutchinson_sq_grads

Encoder = Callable[[Tensor], Tensor]


def plane_bins(codes: np.ndarray, levels: tuple[int, ...], n_bins: int) -> np.ndarray:
    return np.stack([code_bin_index(codes[i], levels[i], n_bins) for i in range(4)])


def calibration_record_stats(
    record: ImageRecord,
    encoder: Encoder,
    n_bins: int,
    share_green: bool,
    checkpoints: tuple[int, ...],
    seed: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Bin counts, probe-averaged diag(JᵀJ) bin sums (for each K) and code histograms.

    Statistics use the central square only: the pixels the 224 center crop can see.
    Keys: counts_<group>, sums_K<K>_<group>, codes_<plane>.
    """
    codes = code_indices(record)
    bins = central_square(plane_bins(codes, record.levels, n_bins))
    x = torch.from_numpy(record.planes).to(device)
    wb = torch.from_numpy(record.wb_rgb).to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    sq = hutchinson_sq_grads(
        lambda planes: encoder(isp_dinov2(planes, wb).unsqueeze(0)), x, max(checkpoints), generator, checkpoints
    )
    out: dict[str, np.ndarray] = {f"counts_{g}": c for g, c in binned_counts(bins, n_bins, share_green).items()}
    for k, diag in sq.items():
        sums = binned_sums(central_square(diag.detach().cpu().numpy()), bins, n_bins, share_green)
        out.update({f"sums_K{k}_{g}": s for g, s in sums.items()})
    central_codes = central_square(codes)
    for i, name in enumerate(CHANNELS):
        out[f"codes_{name}"] = np.bincount(central_codes[i].ravel(), minlength=record.levels[i] + 1)
    return out


@dataclass(frozen=True)
class CalibrationSummary:
    density: dict[str, np.ndarray]  # p per group (integrates to 1)
    counts: dict[str, np.ndarray]  # pixel counts per group and bin
    sensitivity: dict[int, dict[str, np.ndarray]]  # K -> group -> S
    sensitivity_std: dict[int, dict[str, np.ndarray]]  # K -> group -> std across images
    code_counts: dict[str, np.ndarray]  # plane -> calibration histogram over input codes


def aggregate_calibration(
    per_image: list[Mapping[str, np.ndarray]], share_green: bool, checkpoints: tuple[int, ...]
) -> CalibrationSummary:
    if not per_image:
        raise ValueError("no calibration images")
    groups = list(channel_groups(share_green))
    counts = {g: np.stack([d[f"counts_{g}"] for d in per_image]) for g in groups}
    sens: dict[int, dict[str, np.ndarray]] = {}
    std: dict[int, dict[str, np.ndarray]] = {}
    for k in checkpoints:
        sens[k], std[k] = {}, {}
        for g in groups:
            s, sd, _ = aggregate_sensitivity(np.stack([d[f"sums_K{k}_{g}"] for d in per_image]), counts[g])
            sens[k][g], std[k][g] = s, sd
    total = {g: c.sum(axis=0) for g, c in counts.items()}
    return CalibrationSummary(
        density={g: density_from_counts(t) for g, t in total.items()},
        counts=total,
        sensitivity=sens,
        sensitivity_std=std,
        code_counts={p: np.sum([d[f"codes_{p}"] for d in per_image], axis=0) for p in CHANNELS},
    )


def eval_reconstructions(
    record: ImageRecord,
    reconstruct: Mapping[str, Callable[[Tensor], Tensor]],
    encoder: Encoder,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, list[float]]:
    """[feature MSE, cosine error] vs the full-precision reference; reconstruct[name](codes) -> (4, h, w) planes."""
    codes = torch.from_numpy(code_indices(record)).to(device)
    wb = torch.from_numpy(record.wb_rgb).to(device)
    names = list(reconstruct)
    out: dict[str, list[float]] = {}
    with torch.no_grad():
        reference = encoder(isp_dinov2(torch.from_numpy(record.planes).to(device), wb).unsqueeze(0))
        for start in range(0, len(names), batch_size):
            chunk = names[start : start + batch_size]
            images = torch.stack([isp_dinov2(reconstruct[n](codes), wb) for n in chunk])
            mse, cos = feature_errors(reference, encoder(images))
            bad = [n for n, m, c in zip(chunk, mse, cos) if not (np.isfinite(m) and np.isfinite(c))]
            if bad:
                raise FloatingPointError(f"{record.image_id}: non-finite feature error for {bad}")
            out.update({n: [float(m), float(c)] for n, m, c in zip(chunk, mse, cos)})
    return out


def eval_record(
    record: ImageRecord,
    conditions: Mapping[str, list[np.ndarray]],
    encoder: Encoder,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, list[float]]:
    """[feature MSE, cosine error] vs the full-precision reference for each condition's LUTs."""
    reconstruct = {n: (lambda codes, luts=luts: apply_luts(codes, luts)) for n, luts in conditions.items()}
    return eval_reconstructions(record, reconstruct, encoder, device, batch_size)
