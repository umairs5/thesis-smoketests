"""The D2 operator: Lens-Consistent Position Fields for the Qwen2.5-VL vision grid.

For each ViT patch centre u_p (fisheye pixels) we unproject to (θ_p, φ_p) and place the
patch at
    q_p = c′ + s · ρ_k(θ_p) · (cos φ_p, sin φ_p) / Δ,     ρ_k(θ) = k·f·tan(θ / k),
with c′ the grid centre and Δ the patch size in fisheye pixels. k = ∞ gives ρ = f·θ
(equidistant), which for an equidistant lens reproduces the default integer grid exactly.
k = 1 is the pinhole (perspective) re-projection; 1 < k < ∞ interpolates.

Scale: s = 1 / mean_p sqrt(det J̃_p), where J̃ = ∂q/∂g at s = 1 is taken with respect to the
default grid coordinates g = u / Δ (so J̃ = I for k = ∞, s = 1, and the identity holds; the
literal ∂q/∂u would differ by the constant Δ² and break the k = ∞ identity).

LLM positions (2x2 merger): merged token (I, J) gets (mean of its 4 patches' q − 0.5) / 2,
which equals the default (I, J) when q is the default grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

PATCH_SIZE = 14
MERGE_SIZE = 2


class Lens(Protocol):
    center: tuple[float, float]

    def unproject(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...

    def distortion_ratio(self, theta: np.ndarray) -> np.ndarray: ...  # f·θ / r(θ)

    def focal_dtheta_dr(self, theta: np.ndarray) -> np.ndarray: ...  # f · dθ/dr


@dataclass(frozen=True, eq=False)
class PositionField:
    vit: np.ndarray  # (gh, gw, 2) float64, (h, w) per ViT patch
    llm: np.ndarray  # (gh/2, gw/2, 2) float64, (h, w) per merged token
    scale: float = 1.0  # s (1 for non-LCPF fields)


FieldFn = Callable[[int, int], PositionField]  # (gh, gw) -> field


def _check_grid(gh: int, gw: int, merge: int) -> None:
    if gh % merge or gw % merge:
        raise ValueError(f"grid {gh}x{gw} is not divisible by the merge size {merge}")


def merge_positions(vit: np.ndarray, merge: int = MERGE_SIZE) -> np.ndarray:
    """(gh, gw, 2) ViT positions -> (gh/m, gw/m, 2) LLM positions: (block mean − (m−1)/2) / m."""
    gh, gw, _ = vit.shape
    _check_grid(gh, gw, merge)
    blocks = vit.reshape(gh // merge, merge, gw // merge, merge, 2).mean(axis=(1, 3))
    return (blocks - (merge - 1) / 2) / merge


def default_grid(gh: int, gw: int) -> np.ndarray:
    hh, ww = np.meshgrid(np.arange(gh, dtype=np.float64), np.arange(gw, dtype=np.float64), indexing="ij")
    return np.stack([hh, ww], axis=-1)


def default_field(gh: int, gw: int, merge: int = MERGE_SIZE) -> PositionField:
    _check_grid(gh, gw, merge)
    return PositionField(default_grid(gh, gw), default_grid(gh // merge, gw // merge))


def mirror_w_field(gh: int, gw: int, merge: int = MERGE_SIZE) -> PositionField:
    """Width mirrored: w -> gw − 1 − w (ViT) and w -> gw/m − 1 − w (LLM)."""
    f = default_field(gh, gw, merge)
    vit, llm = f.vit.copy(), f.llm.copy()
    vit[..., 1] = gw - 1 - vit[..., 1]
    llm[..., 1] = gw // merge - 1 - llm[..., 1]
    return PositionField(vit, llm)


def rho_k(theta: np.ndarray, k: float) -> np.ndarray:
    """ρ_k / f = k·tan(θ/k); k = ∞ -> θ."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    theta = np.asarray(theta, dtype=np.float64)
    if math.isinf(k):
        return theta.copy()
    if np.any(theta / k >= np.pi / 2):
        raise ValueError(f"θ/k reaches 90° (max θ {np.rad2deg(theta.max()):.1f}°, k={k})")
    return k * np.tan(theta / k)


def rho_k_derivative(theta: np.ndarray, k: float) -> np.ndarray:
    """d(ρ_k/f)/dθ = sec²(θ/k); k = ∞ -> 1."""
    theta = np.asarray(theta, dtype=np.float64)
    if math.isinf(k):
        return np.ones_like(theta)
    return 1.0 / np.cos(theta / k) ** 2


def patch_centers(gh: int, gw: int, image_size: tuple[int, int], patch: int = PATCH_SIZE) -> np.ndarray:
    """ViT patch centres in original-image pixel coordinates (pixel centres at integers), (gh, gw, 2) xy.

    The processor resizes the W x H image to (gw·patch) x (gh·patch); this inverts that resize.
    """
    width, height = image_size
    sx, sy = gw * patch / width, gh * patch / height
    jj, ii = np.meshgrid(np.arange(gw, dtype=np.float64), np.arange(gh, dtype=np.float64))
    return np.stack([(jj + 0.5) * patch / sx - 0.5, (ii + 0.5) * patch / sy - 0.5], axis=-1)


def lcpf_field(
    gh: int,
    gw: int,
    lens: Lens,
    image_size: tuple[int, int],
    k: float,
    theta_limit: float | None = None,
    round_ids: bool = False,
    patch: int = PATCH_SIZE,
    merge: int = MERGE_SIZE,
) -> PositionField:
    """Lens-consistent positions for a gh x gw patch grid of an image of `image_size` (W, H).

    theta_limit (radians): patches beyond it (e.g. black corners outside the image circle)
    are placed as if at theta_limit along their azimuth and excluded from the scale mean.
    """
    _check_grid(gh, gw, merge)
    width, height = image_size
    sx, sy = gw * patch / width, gh * patch / height  # processor resize factors
    xy = patch_centers(gh, gw, image_size, patch)
    c = np.array([(gh - 1) / 2, (gw - 1) / 2])
    theta, _ = lens.unproject(xy)
    valid = np.ones_like(theta, dtype=bool) if theta_limit is None else theta <= theta_limit
    if not np.any(valid):
        raise ValueError("no patch lies within theta_limit")
    theta_c = theta if theta_limit is None else np.minimum(theta, theta_limit)
    # offset from the lens centre in grid units, built from integer grid coordinates so that
    # it is exact (g − c′ is exact; the shift vanishes for a lens centred on the image)
    shift = np.array([((height - 1) / 2 - lens.center[1]) * sy / patch, ((width - 1) / 2 - lens.center[0]) * sx / patch])
    d = (default_grid(gh, gw) - c) + shift
    # radial magnification at s = 1: m = R(r)/r = f·ρ̃_k(θ_c)/r = (ρ̃_k(θ_c)/θ)·(f·θ/r).
    # Patches beyond theta_limit saturate radially along their own azimuth.
    tiny = theta <= 1e-12
    m = np.where(tiny, 1.0, rho_k(theta_c, k) / np.where(tiny, 1.0, theta)) * lens.distortion_ratio(theta)
    det = m * rho_k_derivative(theta_c, k) * lens.focal_dtheta_dr(theta_c)  # tangential × radial = det J̃
    s = 1.0 / float(np.mean(np.sqrt(det[valid])))
    vit = c + s * m[..., None] * d
    if round_ids:
        vit = np.rint(vit)
    llm = merge_positions(vit, merge)
    if round_ids:
        llm = np.rint(llm)
    return PositionField(vit, llm, s)


def lcpf_field_fn(
    lens: Lens, image_size: tuple[int, int], k: float, theta_limit: float | None = None, round_ids: bool = False
) -> FieldFn:
    return lambda gh, gw: lcpf_field(gh, gw, lens, image_size, k, theta_limit, round_ids)


def fishrope_field(
    gh: int, gw: int, lens: Lens, image_size: tuple[int, int], patch: int = PATCH_SIZE, merge: int = MERGE_SIZE
) -> PositionField:
    """FishRoPE baseline (Ahuja et al., arXiv 2604.10391, Eqs. 1-4), reproduced literally for the ViT.

    Per patch centre (u, v): θ from the lens model, φ = atan2(v − c_y, u − c_x) ∈ [−π, π], both in
    radians and unscaled (the paper specifies no scaling). The paper rotates half of each q/k by θ·ω and
    the other half by φ·ω with ω_i = 10000^(−2i/(d/2)); Qwen's ViT RoPE has the same equal split and
    frequencies, so θ goes in the h slot and φ in the w slot. φ's wrap at ±π is left as in the paper
    (unspecified there). LLM ids stay the default grid: FishRoPE defines encoder positions only.
    """
    _check_grid(gh, gw, merge)
    theta, phi = lens.unproject(patch_centers(gh, gw, image_size, patch))
    return PositionField(np.stack([theta, phi], axis=-1), default_grid(gh // merge, gw // merge))


def fishrope_field_fn(lens: Lens, image_size: tuple[int, int]) -> FieldFn:
    return lambda gh, gw: fishrope_field(gh, gw, lens, image_size)
