"""Paired significance tests and bootstrap confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy import stats as sps

# A statistic must reduce along `axis` (like np.mean) so resamples can be vectorised.
Statistic = Callable[..., np.ndarray]


@dataclass(frozen=True)
class McNemarResult:
    n_a_only: int  # A correct, B wrong
    n_b_only: int  # B correct, A wrong
    statistic: float  # exact: min(n_a_only, n_b_only); chi2_cc: chi-square value
    p_value: float
    method: str


@dataclass(frozen=True)
class BootstrapCI:
    point: float
    low: float
    high: float
    alpha: float
    n_resamples: int

    def as_dict(self) -> dict[str, float]:
        return {"point": self.point, "ci_low": self.low, "ci_high": self.high}


def mcnemar(
    a_correct: np.ndarray,
    b_correct: np.ndarray,
    method: Literal["exact", "chi2_cc"] = "exact",
) -> McNemarResult:
    """Two-sided McNemar test on paired per-item correctness of models A and B.

    exact: binomial test on the discordant pairs, p=0.5.
    chi2_cc: chi-square with continuity correction, 1 dof.
    With zero discordant pairs the two models are indistinguishable: p = 1.
    """
    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"need equal-length 1-D arrays, got {a.shape} and {b.shape}")
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    if method == "exact":
        p = 1.0 if n == 0 else float(sps.binomtest(n01, n, 0.5).pvalue)
        return McNemarResult(n01, n10, float(min(n01, n10)), p, method)
    if method == "chi2_cc":
        if n == 0:
            return McNemarResult(n01, n10, 0.0, 1.0, method)
        chi2 = (abs(n01 - n10) - 1) ** 2 / n
        return McNemarResult(n01, n10, float(chi2), float(sps.chi2.sf(chi2, df=1)), method)
    raise ValueError(f"unknown method {method!r}")


def _resample_stats(
    arrays: tuple[np.ndarray, ...],
    combine: Callable[..., np.ndarray],
    n_resamples: int,
    seed: int,
    chunk: int,
) -> np.ndarray:
    """Apply `combine` to row-resampled copies of `arrays` (shared indices across arrays)."""
    n = len(arrays[0])
    rng = np.random.default_rng(seed)
    out = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk):
        size = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        out[start : start + size] = combine(*(arr[idx] for arr in arrays))
    return out


def _percentile_ci(point: float, boot: np.ndarray, alpha: float) -> BootstrapCI:
    low, high = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return BootstrapCI(float(point), float(low), float(high), alpha, len(boot))


def bootstrap_statistic_ci(
    arrays: tuple[np.ndarray, ...],
    statistic: Callable[..., np.ndarray],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    chunk: int = 1_000,
) -> BootstrapCI:
    """Percentile bootstrap CI for any statistic of item-aligned arrays (rows = items).

    `statistic(*resampled)` receives each array with a leading resample axis, shape
    (B, n, ...), and must return shape (B,). Items are resampled jointly across arrays.
    """
    arrs = tuple(np.asarray(a, dtype=np.float64) for a in arrays)
    n = len(arrs[0])
    if n == 0 or any(len(a) != n for a in arrs):
        raise ValueError(f"need non-empty arrays with equal length, got {[a.shape for a in arrs]}")
    point = float(statistic(*(a[None] for a in arrs))[0])
    boot = _resample_stats(arrs, statistic, n_resamples, seed, chunk)
    return _percentile_ci(point, boot, alpha)


def bootstrap_ci(
    values: np.ndarray,
    statistic: Statistic = np.mean,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    chunk: int = 1_000,
) -> BootstrapCI:
    """Percentile bootstrap CI for statistic(values) over items (axis 0)."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"need a 1-D array, got shape {x.shape}")
    return bootstrap_statistic_ci((x,), lambda r: statistic(r, axis=1), n_resamples, alpha, seed, chunk)


def paired_bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    statistic: Statistic = np.mean,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    chunk: int = 1_000,
) -> BootstrapCI:
    """Percentile bootstrap CI for statistic(a) - statistic(b), resampling items jointly."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError(f"need equal-length 1-D arrays, got {x.shape} and {y.shape}")
    return bootstrap_statistic_ci(
        (x, y),
        lambda rx, ry: statistic(rx, axis=1) - statistic(ry, axis=1),
        n_resamples,
        alpha,
        seed,
        chunk,
    )
