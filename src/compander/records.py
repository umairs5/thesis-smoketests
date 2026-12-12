"""One image as the D1 instrument sees it: 4 Bayer planes on an integer code grid + white balance.

Both data sources (real PASCAL RAW NEFs and synthetic RAW from COCO) produce ImageRecords,
so the rest of the pipeline never branches on the source.
"""

from __future__ import annotations

import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.compander.raw import RawPlanes, read_nef
from src.compander.unprocess import unprocess

SYNTHETIC_REFERENCE_BITS = 12
COCO_VAL2017_ZIP = "http://images.cocodataset.org/zips/val2017.zip"


@dataclass(frozen=True, eq=False)
class ImageRecord:
    image_id: str
    planes: np.ndarray  # (4, h, w) float32 in [0,1]; x = code / level
    wb_rgb: np.ndarray  # (3,)
    levels: tuple[int, int, int, int]  # max code per plane (white − black)


def record_from_raw(image_id: str, raw: RawPlanes) -> ImageRecord:
    levels = tuple(raw.white_level - b for b in raw.black_levels)
    return ImageRecord(image_id, raw.planes, raw.wb_rgb, levels)  # type: ignore[arg-type]


def record_from_nef(path: Path) -> ImageRecord:
    return record_from_raw(path.stem, read_nef(path))


def record_from_srgb(image_id: str, srgb: np.ndarray, seed: int, noise: bool = False) -> ImageRecord:
    """Synthetic RAW (Brooks et al. unprocessing) at 12 bits; randomness keyed by (seed, image_id)."""
    if srgb.dtype != np.uint8:
        raise ValueError(f"expected uint8 sRGB, got {srgb.dtype}")
    rng = np.random.default_rng([seed, zlib.crc32(image_id.encode())])
    syn = unprocess(srgb.astype(np.float64) / 255.0, rng, noise=noise, reference_bits=SYNTHETIC_REFERENCE_BITS)
    level = 2**SYNTHETIC_REFERENCE_BITS - 1
    return ImageRecord(image_id, syn.planes, syn.wb_rgb, (level,) * 4)


def code_indices(record: ImageRecord) -> np.ndarray:
    """Integer codes (4, h, w) with planes = codes / levels. Raises if planes are off the grid."""
    levels = np.asarray(record.levels, dtype=np.float64)[:, None, None]
    exact = record.planes.astype(np.float64) * levels
    codes = np.rint(exact)
    if np.max(np.abs(exact - codes)) > 1e-2:
        raise ValueError(f"{record.image_id}: planes are not on the integer code grid")
    return codes.astype(np.int64)


def central_square(arr: np.ndarray) -> np.ndarray:
    """Central min(h, w) square of the last two dims: the region the 224 center crop sees."""
    h, w = arr.shape[-2:]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    return arr[..., top : top + s, left : left + s]


def select_files(names: list[str], n_calibration: int, n_test: int, seed: int) -> dict[str, list[str]]:
    """Disjoint seeded calibration/test selection from a list of file names."""
    pool = sorted(names)
    if len(pool) < n_calibration + n_test:
        raise ValueError(f"only {len(pool)} files, need {n_calibration + n_test}")
    order = np.random.default_rng(seed).permutation(len(pool))
    chosen = [pool[i] for i in order[: n_calibration + n_test]]
    return {"calibration": sorted(chosen[:n_calibration]), "test": sorted(chosen[n_calibration:])}


def fetch_coco_val2017(zip_dir: Path, extract_dir: Path) -> Path:
    """Download val2017.zip once (to Drive) and extract it (to local disk). Returns the image dir."""
    zip_path = zip_dir / "val2017.zip"
    if not zip_path.exists():
        zip_dir.mkdir(parents=True, exist_ok=True)
        tmp = zip_path.with_name(zip_path.name + ".part")
        urllib.request.urlretrieve(COCO_VAL2017_ZIP, tmp)
        tmp.replace(zip_path)
    image_dir = extract_dir / "val2017"
    if not image_dir.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)
    n = len(list(image_dir.glob("*.jpg")))
    if n != 5000:
        raise RuntimeError(f"expected 5000 COCO val2017 images in {image_dir}, found {n}")
    return image_dir
