"""Notebook 04 conditions: which pixels the model sees and which position field it uses.

pixels: "clean" (the pinhole source), "fisheye" (equidistant warp, θ_max at the source corner)
or "rectified" (the fisheye re-projected to a pinhole view with corners at θ_limit).
An LCPF condition (k set) sees fisheye pixels and gets lcpf_field(k) on `target`; a FishRoPE
condition (positions = "fishrope") sees fisheye pixels and gets the FishRoPE (θ, φ) positions on the
ViT; every other condition runs the stock model (no hooks).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from src.lcpf.lens import EquidistantFisheye, default_rectified_view, rectify, warp_to_fisheye
from src.lcpf.positions import FieldFn, fishrope_field_fn, lcpf_field_fn
from src.lcpf.qwen_hooks import mode_fields
from src.lcpf.tangent import processor_size, tangent_mosaic

Pixels = Literal["clean", "fisheye", "rectified", "tangent_grid", "tangent_esa"]
TANGENT_PIXELS = ("tangent_grid", "tangent_esa")
Target = Literal["vit", "llm", "both"]


@dataclass(frozen=True)
class FisheyeSetup:
    theta_max_deg: float  # θ at the source corner
    framing: Literal["corner", "contain"]
    rectified_theta_limit_deg: float  # corners of the rectified pinhole view
    min_pixels: int | None = None  # Qwen processor range; required for tangent mosaics (built at its size)
    max_pixels: int | None = None

    def lens(self, width: int, height: int) -> EquidistantFisheye:
        return EquidistantFisheye.from_size(width, height, self.theta_max_deg, self.framing)


@dataclass(frozen=True)
class Condition:
    name: str
    pixels: Pixels
    k: float | None = None
    target: Target = "both"
    theta_limit_deg: float | None = None  # rectified only: overrides FisheyeSetup.rectified_theta_limit_deg
    fishrope: bool = False  # FishRoPE baseline positions on the ViT (fisheye pixels only)

    @property
    def is_lcpf(self) -> bool:
        return self.k is not None

    @classmethod
    def from_config(cls, name: str, cfg: dict[str, Any]) -> "Condition":
        unknown = set(cfg) - {"pixels", "k", "target", "theta_limit_deg", "positions"}
        if unknown:
            raise ValueError(f"condition {name}: unknown keys {sorted(unknown)}")
        pixels = cfg["pixels"]
        if pixels not in ("clean", "fisheye", "rectified", *TANGENT_PIXELS):
            raise ValueError(f"condition {name}: unknown pixels {pixels!r}")
        k = cfg.get("k")
        if k is not None and (pixels not in ("fisheye", *TANGENT_PIXELS) or float(k) < 1.0):
            raise ValueError(f"condition {name}: LCPF needs fisheye or tangent pixels and k >= 1")
        if "target" in cfg and k is None:
            raise ValueError(f"condition {name}: 'target' only applies to LCPF conditions")
        target = cfg.get("target", "both")
        if target not in ("vit", "llm", "both"):
            raise ValueError(f"condition {name}: unknown target {target!r}")
        limit = cfg.get("theta_limit_deg")
        if limit is not None and (pixels != "rectified" or not 0.0 < float(limit) < 90.0):
            raise ValueError(f"condition {name}: theta_limit_deg needs rectified pixels and a value in (0, 90)")
        positions = cfg.get("positions")
        if positions not in (None, "fishrope"):
            raise ValueError(f"condition {name}: unknown positions {positions!r}")
        if positions == "fishrope" and (pixels != "fisheye" or k is not None):
            raise ValueError(f"condition {name}: FishRoPE needs fisheye pixels and no k")
        return cls(name, pixels, None if k is None else float(k), target, None if limit is None else float(limit),
                   positions == "fishrope")


def parse_conditions(cfg: dict[str, dict[str, Any]]) -> list[Condition]:
    return [Condition.from_config(name, c) for name, c in cfg.items()]


def condition_image(image: np.ndarray, cond: Condition, setup: FisheyeSetup) -> np.ndarray:
    """The RGB uint8 image (H, W, 3) the model sees under `cond` (same size as the source)."""
    if cond.pixels == "clean":
        return image
    height, width = image.shape[:2]
    lens = setup.lens(width, height)
    fisheye = warp_to_fisheye(image, lens)
    if cond.pixels == "fisheye":
        return fisheye
    if cond.pixels in TANGENT_PIXELS:
        if setup.min_pixels is None or setup.max_pixels is None:
            raise ValueError("tangent mosaics need FisheyeSetup.min_pixels and max_pixels (the processor's range)")
        out_h, out_w = processor_size(height, width, setup.min_pixels, setup.max_pixels)
        layout = "grid" if cond.pixels == "tangent_grid" else "esa"
        return tangent_mosaic(fisheye, lens, (out_w, out_h), layout, lens.theta_max)
    limit = setup.rectified_theta_limit_deg if cond.theta_limit_deg is None else cond.theta_limit_deg
    return rectify(fisheye, lens, default_rectified_view(lens, limit))


def condition_hooks(cond: Condition, image_size: tuple[int, int], setup: FisheyeSetup) -> dict[str, FieldFn | None]:
    """position_hooks kwargs: stock for plain conditions; LCPF beyond θ_max saturates (black corners);
    FishRoPE on the ViT only."""
    if cond.fishrope:
        return {"vit": fishrope_field_fn(setup.lens(*image_size), image_size), "llm": None}
    if not cond.is_lcpf:
        return {"vit": None, "llm": None}
    lens = setup.lens(*image_size)
    return mode_fields("lcpf", cond.target, lcpf_field_fn(lens, image_size, cond.k, theta_limit=lens.theta_max))
