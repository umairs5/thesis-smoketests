"""Read NEF files and pack them into 4 half-resolution Bayer planes (R, G1, G2, B)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.compander.channels import CHANNELS


@dataclass(frozen=True, eq=False)
class RawPlanes:
    planes: np.ndarray  # (4, h, w) float32 in [0,1], order CHANNELS
    wb_rgb: np.ndarray  # (3,) camera multipliers normalised to G = 1
    black_levels: tuple[int, ...]  # per plane, order CHANNELS
    white_level: int


def plane_color_indices(raw_pattern: np.ndarray, color_desc: bytes) -> dict[str, tuple[int, int, int]]:
    """Map each plane name to (row offset, col offset, color index) in the 2x2 Bayer cell.

    Uses raw_pattern (no RGGB assumption). The first green in raster order is G1.
    """
    pattern = np.asarray(raw_pattern)
    if pattern.shape != (2, 2):
        raise ValueError(f"expected a 2x2 Bayer raw_pattern, got shape {pattern.shape}")
    desc = color_desc.decode() if isinstance(color_desc, bytes) else color_desc
    out: dict[str, tuple[int, int, int]] = {}
    for dy in range(2):
        for dx in range(2):
            ci = int(pattern[dy, dx])
            letter = desc[ci]
            name = {"R": "R", "B": "B"}.get(letter) or ("G1" if "G1" not in out else "G2")
            if letter not in "RGB" or name in out:
                raise ValueError(f"not an R/G/G/B Bayer pattern: {pattern.tolist()} with {desc!r}")
            out[name] = (dy, dx, ci)
    return out


def pack_bayer(
    raw: np.ndarray,
    raw_pattern: np.ndarray,
    color_desc: bytes,
    black_level_per_channel: list[int],
    white_level: int,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Black-subtract, normalise to [0,1] and split a Bayer mosaic into (4, h/2, w/2).

    Odd trailing rows/columns are dropped. Returns (planes, per-plane black levels).
    """
    if raw.ndim != 2:
        raise ValueError(f"expected a 2-D mosaic, got {raw.shape}")
    h, w = raw.shape[0] // 2 * 2, raw.shape[1] // 2 * 2
    mosaic = raw[:h, :w].astype(np.float32)
    layout = plane_color_indices(raw_pattern, color_desc)
    planes = np.empty((4, h // 2, w // 2), dtype=np.float32)
    blacks = []
    for i, name in enumerate(CHANNELS):
        dy, dx, ci = layout[name]
        black = int(black_level_per_channel[ci])
        if white_level <= black:
            raise ValueError(f"white level {white_level} <= black level {black}")
        planes[i] = np.clip((mosaic[dy::2, dx::2] - black) / (white_level - black), 0.0, 1.0)
        blacks.append(black)
    return planes, tuple(blacks)


def wb_from_camera(camera_whitebalance: list[float], color_desc: bytes) -> np.ndarray:
    """Camera multipliers -> (R, G, B) normalised so G = 1 (a 4th 'G2' entry is ignored)."""
    desc = color_desc.decode() if isinstance(color_desc, bytes) else color_desc
    mult = {letter: float(camera_whitebalance[desc.index(letter)]) for letter in "RGB"}
    if min(mult.values()) <= 0:
        raise ValueError(f"invalid camera white balance {camera_whitebalance}")
    return np.array([mult["R"] / mult["G"], 1.0, mult["B"] / mult["G"]], dtype=np.float32)


def read_nef(path: Path) -> RawPlanes:
    """Read a NEF with rawpy into normalised planes + white balance. Raises if unreadable."""
    import rawpy

    with rawpy.imread(str(path)) as r:
        planes, blacks = pack_bayer(
            r.raw_image_visible,
            r.raw_pattern,
            r.color_desc,
            list(r.black_level_per_channel),
            int(r.white_level),
        )
        wb = wb_from_camera(list(r.camera_whitebalance), r.color_desc)
        return RawPlanes(planes, wb, blacks, int(r.white_level))
