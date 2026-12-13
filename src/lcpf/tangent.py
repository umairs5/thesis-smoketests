"""Lens-aware tangent-plane patch sampling ("locally rectified tokens") for Qwen2.5-VL (notebook 08).

Qwen2.5-VL resizes an image to (H', W') = smart_resize(H, W) (multiples of 28), cuts 14 x 14 ViT patches and
merges 2 x 2 of them, so every 28 x 28 block of the resized image becomes one LLM token. The mosaic is built
directly at (H', W'): slot (r, c) is a 28 x 28 pinhole view of the fisheye on the tangent plane of that
slot's ray, so the processor does not resize it and the token count equals condition B's.

Per slot: a centre ray (θ, φ) from one of two layouts,
- "grid": the ray of the slot's centre pixel in the fisheye (the standard pixel grid);
- "esa":  equal solid angle per slot: slot offsets from the lens centre are read in a Lambert azimuthal
          equal-area plane (R = 2·f_L·sin(θ/2), area element = solid angle), scaled so that R(θ_max) equals the
          fisheye radius of θ_max;
a tangent-plane basis without roll (e_x horizontal: yaw then pitch, image-aligned), and an isotropic angular
pitch matched to the slot's footprint ("grid": the solid angle of the slot's 28 x 28 fisheye pixels;
"esa": the equal per-slot solid angle). Output pixels are sampled bilinearly from the fisheye.

Camera frame: x right, y down, z forward; θ = angle from +z, φ = atan2(y, x) (the lens modules' convention).
"""

from __future__ import annotations

import math
from typing import Literal, Protocol

import numpy as np

from src.lcpf.lens import sample_image

TILE = 28  # 14 px ViT patch x 2 x 2 merger = one LLM token
Layout = Literal["grid", "esa"]


class RayLens(Protocol):
    center: tuple[float, float]

    def unproject(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...

    def project(self, theta: np.ndarray, phi: np.ndarray) -> np.ndarray: ...


def processor_size(height: int, width: int, min_pixels: int, max_pixels: int, factor: int = TILE) -> tuple[int, int]:
    """(H', W') the Qwen2-VL image processor resizes an H x W image to (transformers' smart_resize)."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    return smart_resize(height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)


def directions(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """(θ, φ) -> unit rays (…, 3)."""
    s = np.sin(theta)
    return np.stack([s * np.cos(phi), s * np.sin(phi), np.cos(theta)], axis=-1)


def angles(rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rays (…, 3), not necessarily unit -> (θ, φ)."""
    r = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    return np.arccos(np.clip(r[..., 2], -1.0, 1.0)), np.arctan2(r[..., 1], r[..., 0])


def tangent_basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Image-aligned tangent basis at unit rays d (…, 3): a pinhole camera turned by yaw, then pitch (no roll).

    e_x = (cos α, 0, −sin α) with yaw α = atan2(d_x, d_z) stays horizontal; e_y = d × e_x points down. For
    d = +z this is the image's own x (right) and y (down) axes.
    """
    yaw = np.arctan2(d[..., 0], d[..., 2])
    e_x = np.stack([np.cos(yaw), np.zeros_like(yaw), -np.sin(yaw)], axis=-1)
    e_y = np.cross(d, e_x)
    return e_x, e_y


def pixel_solid_angle(lens: RayLens, xy: np.ndarray, h: float = 0.5) -> np.ndarray:
    """Solid angle (sr) seen by one pixel at xy (…, 2): |∂d/∂x × ∂d/∂y| by central differences."""
    xy = np.asarray(xy, dtype=np.float64)
    dx, dy = np.array([h, 0.0]), np.array([0.0, h])
    ray = lambda p: directions(*lens.unproject(p))  # noqa: E731
    jx = (ray(xy + dx) - ray(xy - dx)) / (2 * h)
    jy = (ray(xy + dy) - ray(xy - dy)) / (2 * h)
    return np.linalg.norm(np.cross(jx, jy), axis=-1)


def slot_centers(n_rows: int, n_cols: int, out_size: tuple[int, int], src_size: tuple[int, int], tile: int = TILE) -> np.ndarray:
    """Slot centres in source-image pixel coordinates (n_rows, n_cols, 2) xy; out/src sizes are (W, H)."""
    (ow, oh), (sw, sh) = out_size, src_size
    jj, ii = np.meshgrid(np.arange(n_cols, dtype=np.float64), np.arange(n_rows, dtype=np.float64))
    x_out, y_out = (jj + 0.5) * tile - 0.5, (ii + 0.5) * tile - 0.5
    return np.stack([(x_out + 0.5) * sw / ow - 0.5, (y_out + 0.5) * sh / oh - 0.5], axis=-1)


def lambert_scale(lens: RayLens, theta_max: float) -> float:
    """f_L (source pixels) with 2·f_L·sin(θ_max/2) = the fisheye radius of θ_max."""
    edge = lens.project(np.array(theta_max), np.array(0.0))
    r_max = float(np.hypot(edge[0] - lens.center[0], edge[1] - lens.center[1]))
    return r_max / (2.0 * math.sin(theta_max / 2.0))


def slot_rays(
    lens: RayLens, centers: np.ndarray, layout: Layout, theta_max: float, scale: float, tile: int = TILE
) -> tuple[np.ndarray, np.ndarray]:
    """Centre ray (θ, φ) and isotropic angular pitch (rad per output pixel) of every slot.

    scale: source pixels per output pixel (the mosaic is built at the processor size, not the source size).
    """
    if layout == "grid":
        theta, phi = lens.unproject(centers)
        footprint = pixel_solid_angle(lens, centers) * (tile * scale) ** 2  # slot's fisheye footprint (sr)
        return directions(theta, phi), np.sqrt(footprint) / tile
    if layout == "esa":
        f_l = lambert_scale(lens, theta_max)
        dx, dy = centers[..., 0] - lens.center[0], centers[..., 1] - lens.center[1]
        theta = 2.0 * np.arcsin(np.clip(np.hypot(dx, dy) / (2.0 * f_l), 0.0, 1.0))
        footprint = (tile * scale / f_l) ** 2  # equal solid angle per slot (Lambert area = solid angle)
        return directions(theta, np.arctan2(dy, dx)), np.full(theta.shape, math.sqrt(footprint) / tile)
    raise ValueError(f"unknown layout {layout!r}")


def tangent_source_map(lens: RayLens, rays: np.ndarray, pitch: np.ndarray, tile: int = TILE) -> np.ndarray:
    """Source pixel coordinates (n_rows·tile, n_cols·tile, 2) for every mosaic pixel.

    Output pixel (i, j) of slot (r, c) looks along d + u·e_x + v·e_y with u = (j − (tile−1)/2)·pitch and
    v = (i − (tile−1)/2)·pitch on the slot's tangent plane.
    """
    n_rows, n_cols = rays.shape[:2]
    e_x, e_y = tangent_basis(rays)
    o = (np.arange(tile, dtype=np.float64) - (tile - 1) / 2.0)
    u = o[None, None, None, :] * pitch[..., None, None]  # (r, c, 1, tile) -> columns
    v = o[None, None, :, None] * pitch[..., None, None]  # (r, c, tile, 1) -> rows
    ray = rays[:, :, None, None, :] + u[..., None] * e_x[:, :, None, None, :] + v[..., None] * e_y[:, :, None, None, :]
    src = lens.project(*angles(ray))  # (r, c, tile, tile, 2)
    return src.transpose(0, 2, 1, 3, 4).reshape(n_rows * tile, n_cols * tile, 2)


def tangent_mosaic(
    fisheye: np.ndarray,
    lens: RayLens,
    out_size: tuple[int, int],
    layout: Layout,
    theta_max: float,
    tile: int = TILE,
) -> np.ndarray:
    """Locally rectified mosaic (H', W', 3) of a fisheye image; out_size = (W', H'), multiples of `tile`."""
    ow, oh = out_size
    if ow % tile or oh % tile:
        raise ValueError(f"mosaic size {ow}x{oh} is not a multiple of {tile}")
    sh, sw = fisheye.shape[:2]
    centers = slot_centers(oh // tile, ow // tile, out_size, (sw, sh), tile)
    scale = math.sqrt((sw / ow) * (sh / oh))
    rays, pitch = slot_rays(lens, centers, layout, theta_max, scale, tile)
    return sample_image(fisheye, tangent_source_map(lens, rays, pitch, tile))
