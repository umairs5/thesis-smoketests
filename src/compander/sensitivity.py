"""Input sensitivity of the frozen encoder: S_c(x) = E[diag(JᵀJ)] per channel and intensity bin.

diag(JᵀJ) is estimated with random vector–Jacobian products (Hutchinson): for u ~ N(0, I)
in feature space, g = Jᵀu satisfies E[g_i²] = (JᵀJ)_ii.
"""

from __future__ import annotations

from typing import Callable, Literal

import numpy as np
import torch
from torch import Tensor

from src.compander.channels import channel_groups

DINOV2_HUB = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"  # pinned 2026-06-03
DINOV2_MODEL = "dinov2_vits14_reg"
TOKEN_KEYS = {"patch": "x_norm_patchtokens", "cls": "x_norm_clstoken"}


def load_dinov2(device: torch.device, name: str = DINOV2_MODEL) -> torch.nn.Module:
    """Frozen DINOv2 from torch.hub at a pinned commit (downloads code + weights)."""
    model = torch.hub.load(DINOV2_HUB, name, trust_repo=True)
    return model.eval().requires_grad_(False).to(device)


def dinov2_encoder(model: torch.nn.Module, token: Literal["patch", "cls"] = "patch") -> Callable[[Tensor], Tensor]:
    """(n, 3, 224, 224) normalised images -> normalised patch tokens (n, T, D) or CLS (n, D)."""
    key = TOKEN_KEYS[token]
    return lambda images: model.forward_features(images)[key]


def hutchinson_sq_grads(
    fn: Callable[[Tensor], Tensor],
    x: Tensor,
    n_probes: int,
    generator: torch.Generator,
    checkpoints: tuple[int, ...],
) -> dict[int, Tensor]:
    """Running mean over probes of (Jᵀu_k)², returned after each K in `checkpoints`.

    One forward pass, one vector–Jacobian product per probe. Raises on non-finite gradients.
    """
    if not checkpoints or max(checkpoints) > n_probes:
        raise ValueError(f"checkpoints {checkpoints} must be within 1..{n_probes}")
    x = x.detach().requires_grad_(True)
    out = fn(x)
    acc = torch.zeros_like(x)
    result: dict[int, Tensor] = {}
    for k in range(n_probes):
        u = torch.randn(out.shape, generator=generator, device=out.device, dtype=out.dtype)
        (g,) = torch.autograd.grad(out, x, grad_outputs=u, retain_graph=k < n_probes - 1)
        if not torch.isfinite(g).all():
            raise FloatingPointError(f"non-finite input gradient at probe {k}")
        acc += g * g
        if k + 1 in checkpoints:
            result[k + 1] = acc / (k + 1)
    return result


def binned_sums(
    values: np.ndarray, bins: np.ndarray, n_bins: int, share_green: bool
) -> dict[str, np.ndarray]:
    """Sum of per-pixel `values` (4, h, w) in each intensity bin, per curve group."""
    if values.shape != bins.shape or values.shape[0] != 4:
        raise ValueError(f"values {values.shape} and bins {bins.shape} must both be (4, h, w)")
    return {
        group: sum(
            np.bincount(bins[i].ravel(), weights=values[i].ravel().astype(np.float64), minlength=n_bins)
            for i in idx
        )
        for group, idx in channel_groups(share_green).items()
    }


def binned_counts(bins: np.ndarray, n_bins: int, share_green: bool) -> dict[str, np.ndarray]:
    return {
        group: sum(np.bincount(bins[i].ravel(), minlength=n_bins) for i in idx).astype(np.int64)
        for group, idx in channel_groups(share_green).items()
    }


def aggregate_sensitivity(sums: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool per-image bin sums/counts (n_images, n_bins) into (S, std across images, total counts).

    S is the pixel-weighted mean of diag(JᵀJ) per bin (0 where no pixel fell in the bin).
    The std is over per-image bin means, ignoring images with no pixel in the bin (NaN if < 2).
    """
    total = counts.sum(axis=0)
    s = np.divide(sums.sum(axis=0), total, out=np.zeros(sums.shape[1]), where=total > 0)
    per_image = np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0)
    n_valid = np.sum(counts > 0, axis=0)
    std = np.full(sums.shape[1], np.nan)
    ok = n_valid >= 2
    std[ok] = np.nanstd(per_image[:, ok], axis=0, ddof=1)
    return s, std, total
