"""Synthetic RAW from sRGB (fallback data for the feature-MSE test only).

Inverse ISP of Brooks et al., "Unprocessing Images for Learned Raw Denoising", CVPR 2019:
inverse tone map (smoothstep) -> inverse gamma -> sRGB->camera CCM -> inverse WB/brightness
gains with highlight preservation -> RGGB mosaic. Constants follow the paper's reference code.
Our forward ISP (isp.py) has no CCM or tone map; it is the fixed instrument either way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RGB2XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
XYZ2CAMS = np.array(
    [
        [[1.0234, -0.2969, -0.2266], [-0.5625, 1.6328, -0.0469], [-0.0703, 0.2188, 0.6406]],
        [[0.4913, -0.0541, -0.0202], [-0.613, 1.3513, 0.2906], [-0.1564, 0.2151, 0.7183]],
        [[0.838, -0.263, -0.0639], [-0.2887, 1.0725, 0.2496], [-0.0627, 0.1427, 0.5438]],
        [[0.6596, -0.2079, -0.0562], [-0.4782, 1.3016, 0.1933], [-0.097, 0.1581, 0.5181]],
    ]
)
HIGHLIGHT_INFLECTION = 0.9


@dataclass(frozen=True, eq=False)
class SyntheticRaw:
    planes: np.ndarray  # (4, h/2, w/2) float32 in [0,1], order R, G1, G2, B
    wb_rgb: np.ndarray  # (3,) gains the forward ISP should apply: (red_gain, 1, blue_gain)
    rgb2cam: np.ndarray  # (3, 3)
    rgb_gain: float


def random_ccm(rng: np.random.Generator) -> np.ndarray:
    """Random convex combination of camera XYZ->cam matrices, composed with sRGB->XYZ."""
    weights = rng.uniform(1e-8, 1e8, size=(len(XYZ2CAMS), 1, 1))
    xyz2cam = (XYZ2CAMS * weights).sum(axis=0) / weights.sum(axis=0)
    rgb2cam = xyz2cam @ RGB2XYZ
    return rgb2cam / rgb2cam.sum(axis=-1, keepdims=True)


def random_gains(rng: np.random.Generator) -> tuple[float, float, float]:
    """(rgb_gain, red_gain, blue_gain) as sampled in Brooks et al."""
    rgb_gain = 1.0 / rng.normal(0.8, 0.1)
    return float(rgb_gain), float(rng.uniform(1.9, 2.4)), float(rng.uniform(1.5, 1.9))


def smoothstep(x: np.ndarray) -> np.ndarray:
    return 3.0 * x**2 - 2.0 * x**3


def inverse_smoothstep(y: np.ndarray) -> np.ndarray:
    y = np.clip(y, 0.0, 1.0)
    return 0.5 - np.sin(np.arcsin(1.0 - 2.0 * y) / 3.0)


def gamma_expansion(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 1e-8) ** 2.2


def apply_ccm(img: np.ndarray, ccm: np.ndarray) -> np.ndarray:
    """(h, w, 3) @ ccm^T."""
    return img @ ccm.T


def safe_invert_gains(img: np.ndarray, rgb_gain: float, red_gain: float, blue_gain: float) -> np.ndarray:
    """Invert WB and brightness gains, smoothly preserving highlights near saturation."""
    gains = np.array([1.0 / red_gain, 1.0, 1.0 / blue_gain]) / rgb_gain
    gray = img.mean(axis=-1, keepdims=True)
    mask = (np.maximum(gray - HIGHLIGHT_INFLECTION, 0.0) / (1.0 - HIGHLIGHT_INFLECTION)) ** 2
    safe = np.maximum(mask + (1.0 - mask) * gains, gains)
    return img * safe


def mosaic_rggb(img: np.ndarray) -> np.ndarray:
    """(h, w, 3) -> (4, h/2, w/2) planes R, G1 (red row), G2 (blue row), B."""
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    img = img[:h, :w]
    return np.stack([img[0::2, 0::2, 0], img[0::2, 1::2, 1], img[1::2, 0::2, 1], img[1::2, 1::2, 2]])


def add_noise(planes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Heteroscedastic shot + read noise with Brooks et al.'s random noise levels."""
    log_shot = rng.uniform(np.log(1e-4), np.log(0.012))
    log_read = 2.18 * log_shot + 1.20 + rng.normal(0.0, 0.26)
    variance = planes * np.exp(log_shot) + np.exp(log_read)
    return np.clip(planes + rng.normal(0.0, np.sqrt(variance)), 0.0, 1.0)


def quantize_reference(planes: np.ndarray, bits: int = 12) -> np.ndarray:
    """Emulate the high-precision reference ADC (default 12-bit, uniform)."""
    levels = 2**bits - 1
    return (np.rint(planes * levels) / levels).astype(np.float32)


def unprocess(
    srgb: np.ndarray, rng: np.random.Generator, noise: bool = False, reference_bits: int = 12
) -> SyntheticRaw:
    """sRGB image (h, w, 3) in [0,1] -> synthetic Bayer planes at `reference_bits`."""
    if srgb.ndim != 3 or srgb.shape[-1] != 3:
        raise ValueError(f"expected (h, w, 3) sRGB, got {srgb.shape}")
    if srgb.min() < 0.0 or srgb.max() > 1.0:
        raise ValueError("sRGB values must lie in [0,1]")
    rgb2cam = random_ccm(rng)
    rgb_gain, red_gain, blue_gain = random_gains(rng)
    x = gamma_expansion(inverse_smoothstep(srgb.astype(np.float64)))
    x = apply_ccm(x, rgb2cam)
    x = np.clip(safe_invert_gains(x, rgb_gain, red_gain, blue_gain), 0.0, 1.0)
    planes = mosaic_rggb(x)
    if noise:
        planes = add_noise(planes, rng)
    return SyntheticRaw(
        quantize_reference(planes, reference_bits),
        np.array([red_gain, 1.0, blue_gain], dtype=np.float32),
        rgb2cam,
        rgb_gain,
    )
