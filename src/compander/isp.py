"""Fixed, differentiable ISP: 4 Bayer planes -> RGB -> WB -> clip -> gamma -> (resize/crop/normalise).

Identical for every compander curve. Accepts (4, h, w) or (N, 4, h, w) tensors.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
GAMMA = 2.2
GAMMA_FLOOR = 1e-4
DINO_SIZE = 224


def planes_to_rgb(planes: Tensor) -> Tensor:
    """(…, 4, h, w) -> (…, 3, h, w), averaging G1 and G2 (no demosaic)."""
    r, g1, g2, b = planes.unbind(-3)
    return torch.stack([r, 0.5 * (g1 + g2), b], dim=-3)


def white_balance(rgb: Tensor, wb_rgb: Tensor) -> Tensor:
    """Multiply by per-channel gains; wb_rgb is (3,) or (N, 3)."""
    return rgb * wb_rgb[..., :, None, None]


def gamma_encode(rgb: Tensor) -> Tensor:
    return rgb.clamp(min=GAMMA_FLOOR) ** (1.0 / GAMMA)


def render_rgb(planes: Tensor, wb_rgb: Tensor) -> Tensor:
    """Half-resolution display RGB in [GAMMA_FLOOR^(1/2.2), 1] (detector input)."""
    return gamma_encode(white_balance(planes_to_rgb(planes), wb_rgb).clamp(0.0, 1.0))


def resize_center_crop(img: Tensor, size: int = DINO_SIZE) -> Tensor:
    """Resize the short side to `size` (bilinear, antialiased), then center-crop size x size."""
    batched = img.dim() == 4
    x = img if batched else img.unsqueeze(0)
    h, w = x.shape[-2:]
    scale = size / min(h, w)
    new_h, new_w = max(size, round(h * scale)), max(size, round(w * scale))
    x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=True)
    top, left = (new_h - size) // 2, (new_w - size) // 2
    x = x[..., top : top + size, left : left + size]
    return x if batched else x.squeeze(0)


def imagenet_normalize(img: Tensor) -> Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=img.dtype, device=img.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=img.dtype, device=img.device)[:, None, None]
    return (img - mean) / std


def isp_dinov2(planes: Tensor, wb_rgb: Tensor, size: int = DINO_SIZE) -> Tensor:
    """Full ISP for the DINOv2 instrument: render -> resize/crop -> ImageNet normalisation."""
    return imagenet_normalize(resize_center_crop(render_rgb(planes, wb_rgb), size))
