"""Compander curves g: [0,1] -> [0,1], piecewise-linear on N uniform intensity bins.

Every curve (baselines included) is represented by its values at the N+1 knots
x_i = i/N, with g(0) = 0, g(1) = 1 and strictly increasing values in between.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

DEFAULT_N_BINS = 64
SLOPE_EPS = 1e-8
LOG_MUS = (10.0, 100.0, 1000.0)
GAMMAS = tuple(float(g) for g in np.linspace(0.1, 1.0, 20))


@dataclass(frozen=True, eq=False)
class Curve:
    name: str
    y: np.ndarray  # g at the knots, shape (N+1,)
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        y = np.asarray(self.y, dtype=np.float64)
        if y.ndim != 1 or len(y) < 2:
            raise ValueError(f"knot values must be 1-D with >= 2 entries, got {y.shape}")
        if y[0] != 0.0 or y[-1] != 1.0:
            raise ValueError(f"need g(0)=0 and g(1)=1, got {y[0]} and {y[-1]}")
        if not np.all(np.diff(y) > 0):
            raise ValueError("compander must be strictly increasing")
        object.__setattr__(self, "y", y)

    @property
    def n_bins(self) -> int:
        return len(self.y) - 1

    @property
    def knots(self) -> np.ndarray:
        return np.linspace(0.0, 1.0, self.n_bins + 1)

    @property
    def slopes(self) -> np.ndarray:
        """g' on each bin, shape (N,)."""
        return np.diff(self.y) * self.n_bins

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.interp(x, self.knots, self.y)

    def inverse(self, v: np.ndarray) -> np.ndarray:
        return np.interp(v, self.y, self.knots)


def curve_from_function(
    name: str, fn: Callable[[np.ndarray], np.ndarray], n_bins: int, params: dict[str, Any]
) -> Curve:
    """Sample an analytic g with g(0)=0, g(1)=1 at the knots."""
    knots = np.linspace(0.0, 1.0, n_bins + 1)
    y = np.asarray(fn(knots), dtype=np.float64)
    if abs(y[0]) > 1e-12 or abs(y[-1] - 1.0) > 1e-12:
        raise ValueError(f"{name}: g(0)={y[0]}, g(1)={y[-1]}; expected 0 and 1")
    y[0], y[-1] = 0.0, 1.0
    return Curve(name, y, params)


def linear_curve(n_bins: int = DEFAULT_N_BINS) -> Curve:
    return curve_from_function("linear", lambda x: x, n_bins, {})


def log_curve(mu: float, n_bins: int = DEFAULT_N_BINS) -> Curve:
    if mu <= 0:
        raise ValueError(f"mu must be > 0, got {mu}")
    return curve_from_function(
        "log", lambda x: np.log1p(mu * x) / np.log1p(mu), n_bins, {"mu": float(mu)}
    )


def gamma_curve(gamma: float, n_bins: int = DEFAULT_N_BINS) -> Curve:
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    return curve_from_function("gamma", lambda x: x**gamma, n_bins, {"gamma": float(gamma)})


def curve_from_slopes(
    name: str, slopes: np.ndarray, eps: float = SLOPE_EPS, params: dict[str, Any] | None = None
) -> Curve:
    """g = normalised cumulative sum of per-bin slopes.

    Slopes are first scaled to mean 1 (so g' integrates to 1 and `eps` is unit-free),
    then floored at `eps` so the curve is strictly increasing and invertible.
    """
    s = np.asarray(slopes, dtype=np.float64)
    if s.ndim != 1 or len(s) == 0:
        raise ValueError(f"slopes must be a non-empty 1-D array, got {s.shape}")
    if not np.all(np.isfinite(s)) or np.any(s < 0):
        raise ValueError("slopes must be finite and non-negative")
    if s.sum() <= 0:
        raise ValueError("all slopes are zero")
    s = np.maximum(s / s.mean(), eps)
    y = np.concatenate([[0.0], np.cumsum(s)]) / s.sum()
    y[-1] = 1.0
    return Curve(name, y, params or {})


def density_only_curve(density: np.ndarray, eps: float = SLOPE_EPS) -> Curve:
    """g' ∝ p^(1/3): MSE-optimal companding for the input distribution alone."""
    return curve_from_slopes("density_only", np.cbrt(_nonneg(density, "density")), eps)


def proposed_curve(sensitivity: np.ndarray, density: np.ndarray, eps: float = SLOPE_EPS) -> Curve:
    """g' ∝ (S·p)^(1/3): sensitivity-weighted optimal companding (the D1 operator)."""
    s = _nonneg(sensitivity, "sensitivity")
    p = _nonneg(density, "density")
    if s.shape != p.shape:
        raise ValueError(f"sensitivity {s.shape} and density {p.shape} must match")
    return curve_from_slopes("proposed", np.cbrt(s * p), eps)


def bin_index(values: np.ndarray, n_bins: int = DEFAULT_N_BINS) -> np.ndarray:
    """Uniform bin of each value on [0,1]; x = 1 falls in the last bin. Values outside raise."""
    v = np.asarray(values)
    if v.size and (v.min() < 0.0 or v.max() > 1.0):
        raise ValueError(f"values must lie in [0,1], got [{v.min()}, {v.max()}]")
    return np.minimum((v * n_bins).astype(np.int64), n_bins - 1)


def code_bin_index(codes: np.ndarray, level: int, n_bins: int = DEFAULT_N_BINS) -> np.ndarray:
    """Exact integer version of bin_index for x = code / level (RAW codes 0..level)."""
    c = np.asarray(codes, dtype=np.int64)
    if c.size and (c.min() < 0 or c.max() > level):
        raise ValueError(f"codes must lie in [0, {level}]")
    return np.minimum(c * n_bins // level, n_bins - 1)


def histogram_counts(values: np.ndarray, n_bins: int = DEFAULT_N_BINS) -> np.ndarray:
    """Pixel counts per uniform intensity bin on [0,1]. Values outside [0,1] raise."""
    return np.bincount(bin_index(values, n_bins).ravel(), minlength=n_bins).astype(np.int64)


def density_from_counts(counts: np.ndarray) -> np.ndarray:
    """Normalised histogram as a density on [0,1] (integrates to 1)."""
    c = np.asarray(counts, dtype=np.float64)
    total = c.sum()
    if total <= 0:
        raise ValueError("histogram is empty")
    return c / total * len(c)


def _nonneg(a: np.ndarray, what: str) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError(f"{what} must be a finite, non-negative 1-D array")
    return arr
