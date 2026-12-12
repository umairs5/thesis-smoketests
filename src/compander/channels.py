"""Bayer plane order and channel grouping (G1/G2 may share one curve)."""

from __future__ import annotations

from typing import Mapping, TypeVar

import numpy as np

CHANNELS = ("R", "G1", "G2", "B")  # plane order everywhere in D1

T = TypeVar("T")


def channel_groups(share_green: bool = True) -> dict[str, tuple[int, ...]]:
    """Curve groups -> plane indices. With share_green, G1 and G2 pool into group 'G'."""
    if share_green:
        return {"R": (0,), "G": (1, 2), "B": (3,)}
    return {"R": (0,), "G1": (1,), "G2": (2,), "B": (3,)}


def group_values(planes: np.ndarray, share_green: bool = True) -> dict[str, np.ndarray]:
    """Flattened pixel values per curve group from a (4, h, w) plane stack."""
    if planes.ndim != 3 or planes.shape[0] != 4:
        raise ValueError(f"expected (4, h, w) planes, got {planes.shape}")
    return {
        group: np.concatenate([planes[i].ravel() for i in idx])
        for group, idx in channel_groups(share_green).items()
    }


def expand_to_channels(per_group: Mapping[str, T], share_green: bool = True) -> dict[str, T]:
    """Per-group objects (curves, LUTs, ...) -> per-plane dict keyed by CHANNELS."""
    out: dict[str, T] = {}
    for group, idx in channel_groups(share_green).items():
        if group not in per_group:
            raise KeyError(f"missing group {group!r}; have {sorted(per_group)}")
        for i in idx:
            out[CHANNELS[i]] = per_group[group]
    return out
