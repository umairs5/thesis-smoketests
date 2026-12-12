"""B-bit companded quantization: encode, decode (inverse or centroid), predicted distortion."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from src.compander.channels import CHANNELS
from src.compander.curves import Curve


def n_levels(bits: int) -> int:
    """Largest code value, 2^B − 1."""
    if not 1 <= bits <= 16:
        raise ValueError(f"bits must be in [1, 16], got {bits}")
    return 2**bits - 1


def encode(x: np.ndarray, curve: Curve, bits: int) -> np.ndarray:
    """q = round((2^B − 1)·g(x)) as uint16. x must lie in [0,1]."""
    x = np.asarray(x)
    if x.size and (x.min() < 0.0 or x.max() > 1.0):
        raise ValueError(f"x must lie in [0,1], got [{x.min()}, {x.max()}]")
    return np.rint(n_levels(bits) * curve(x)).astype(np.uint16)


def decode(q: np.ndarray, curve: Curve, bits: int) -> np.ndarray:
    """x̂ = g⁻¹(q / (2^B − 1)) via the interpolated inverse."""
    return curve.inverse(np.asarray(q, dtype=np.float64) / n_levels(bits))


def fit_centroids(x: np.ndarray, curve: Curve, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Centroid decoder: mean calibration x per code. Returns (lut, counts).

    Codes that receive no calibration pixels decode to g⁻¹(q/L), the default decoder;
    `counts` exposes how many codes that affects so the caller can report it.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    q = encode(x, curve, bits)
    size = n_levels(bits) + 1
    counts = np.bincount(q, minlength=size)
    sums = np.bincount(q, weights=x, minlength=size)
    lut = decode(np.arange(size), curve, bits)
    seen = counts > 0
    lut[seen] = sums[seen] / counts[seen]
    return lut, counts


def quantize_planes(
    planes: np.ndarray,
    curves: Mapping[str, Curve],
    bits: int,
    centroid_luts: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Encode + decode a (4, h, w) stack with one curve per plane (keys = CHANNELS)."""
    if planes.ndim != 3 or planes.shape[0] != 4:
        raise ValueError(f"expected (4, h, w) planes, got {planes.shape}")
    out = np.empty(planes.shape, dtype=np.float32)
    for i, name in enumerate(CHANNELS):
        q = encode(planes[i], curves[name], bits)
        out[i] = centroid_luts[name][q] if centroid_luts is not None else decode(q, curves[name], bits)
    return out


def predicted_distortion(
    curve: Curve, sensitivity: np.ndarray, density: np.ndarray, bits: int
) -> float:
    """High-resolution prediction D(g) ≈ 1/(12·2^{2B}) · ∫ S·p / g'² dx, per bin.

    Note the 2^{2B} convention: the actual step of this encoder is 1/(2^B − 1), so
    measured MSE ≈ D · (2^B / (2^B − 1))² (a fixed factor per B, ~14% at B = 4).
    Valid only where each bin gets many codes. Pass the same calibration p the curve was
    built from: bins empty in p get slope ≈ eps, and any mass placed there explodes D.
    """
    s = np.asarray(sensitivity, dtype=np.float64)
    p = np.asarray(density, dtype=np.float64)
    if s.shape != (curve.n_bins,) or p.shape != (curve.n_bins,):
        raise ValueError(f"S {s.shape} and p {p.shape} must both have shape ({curve.n_bins},)")
    integral = float(np.sum(s * p / curve.slopes**2) / curve.n_bins)
    return integral / (12.0 * 4.0**bits)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
