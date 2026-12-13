"""Lens models and image warps for D2.

Pixel convention: pixel centres sit at integer coordinates; the principal point is the
image centre ((W−1)/2, (H−1)/2). θ is the angle from the optical axis, φ the azimuth.

- EquidistantFisheye: synthesise a fisheye (r = f·θ) from a pinhole image whose corner
  is assumed to lie at θ_max (default 80°). Output has the same size (see from_size framing).
- PinholeView + rectify(): pinhole re-projection of a fisheye with limited FOV (condition F).
- KannalaBrandt: θ_d = θ(1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸) with Newton unprojection (real lenses).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import cv2
import numpy as np

PointMap = Callable[[np.ndarray], np.ndarray]  # (N, 2) xy -> (N, 2) xy (NaN where undefined)


@dataclass(frozen=True)
class EquidistantFisheye:
    width: int
    height: int
    theta_max: float  # radians, at the image corner
    f_src: float  # focal length of the assumed source pinhole
    f_fish: float  # focal length of the equidistant output

    @classmethod
    def from_size(
        cls,
        width: int,
        height: int,
        theta_max_deg: float = 80.0,
        framing: Literal["corner", "contain"] = "corner",
    ) -> "EquidistantFisheye":
        """Source corner at θ_max; f_src = r_corner / tan θ_max.

        framing="corner" (spec): f_fish = r_corner / θ_max, so output corners map to source
          corners. At θ_max = 80° this keeps only ~30% of the source area (mid-edges are cut).
        framing="contain": the largest f_fish that keeps the whole source inside the frame;
          the fisheye corners beyond the source are black.
        """
        if not 0.0 < theta_max_deg < 90.0:
            raise ValueError(f"theta_max must be in (0, 90) degrees, got {theta_max_deg}")
        theta_max = float(np.deg2rad(theta_max_deg))
        cx, cy = (width - 1) / 2, (height - 1) / 2
        r_corner = float(np.hypot(cx, cy))
        f_src = r_corner / np.tan(theta_max)
        if framing == "corner":
            f_fish = r_corner / theta_max
        elif framing == "contain":
            f_fish = min(cx / np.arctan(cx / f_src), cy / np.arctan(cy / f_src))
        else:
            raise ValueError(f"unknown framing {framing!r}")
        return cls(width, height, theta_max, float(f_src), float(f_fish))

    @property
    def center(self) -> tuple[float, float]:
        return (self.width - 1) / 2, (self.height - 1) / 2

    def distortion_ratio(self, theta: np.ndarray) -> np.ndarray:
        """f·θ / r(θ): exactly 1 for an equidistant lens."""
        return np.ones_like(np.asarray(theta, dtype=np.float64))

    def focal_dtheta_dr(self, theta: np.ndarray) -> np.ndarray:
        """f · dθ/dr: exactly 1 for an equidistant lens."""
        return np.ones_like(np.asarray(theta, dtype=np.float64))

    def unproject(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fisheye pixel coordinates (…, 2) -> (θ, φ)."""
        dx, dy = _offsets(xy, self.center)
        return np.hypot(dx, dy) / self.f_fish, np.arctan2(dy, dx)

    def project(self, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """(θ, φ) -> fisheye pixel coordinates (…, 2)."""
        return _polar_to_xy(self.f_fish * theta, phi, self.center)

    def fisheye_to_source(self, xy: np.ndarray) -> np.ndarray:
        """Fisheye pixels -> source pinhole pixels (NaN where θ ≥ 90°)."""
        theta, phi = self.unproject(xy)
        r_src = np.where(theta < np.pi / 2, self.f_src * np.tan(np.minimum(theta, np.pi / 2 - 1e-9)), np.nan)
        return _polar_to_xy(r_src, phi, self.center)

    def source_to_fisheye(self, xy: np.ndarray) -> np.ndarray:
        """Source pinhole pixels -> fisheye pixels."""
        dx, dy = _offsets(xy, self.center)
        theta = np.arctan(np.hypot(dx, dy) / self.f_src)
        return self.project(theta, np.arctan2(dy, dx))


@dataclass(frozen=True)
class PinholeView:
    width: int
    height: int
    f: float
    theta_limit: float  # radians; pixels beyond it are black

    @property
    def center(self) -> tuple[float, float]:
        return (self.width - 1) / 2, (self.height - 1) / 2


def default_rectified_view(lens: EquidistantFisheye, theta_limit_deg: float = 60.0) -> PinholeView:
    """Same-size pinhole view whose corners lie at θ_limit (fills the frame, no black)."""
    theta_limit = float(np.deg2rad(theta_limit_deg))
    r_corner = float(np.hypot((lens.width - 1) / 2, (lens.height - 1) / 2))
    return PinholeView(lens.width, lens.height, r_corner / np.tan(theta_limit), theta_limit)


def warp_to_fisheye(image: np.ndarray, lens: EquidistantFisheye) -> np.ndarray:
    """Bilinear equidistant warp of a pinhole image; pixels outside the source are black."""
    _check_size(image, lens.width, lens.height)
    grid = _pixel_grid(lens.width, lens.height)
    return _remap(image, lens.fisheye_to_source(grid))


def rectify(fisheye: np.ndarray, lens: EquidistantFisheye, view: PinholeView) -> np.ndarray:
    """Re-project a fisheye image to a pinhole view, black beyond view.theta_limit."""
    _check_size(fisheye, lens.width, lens.height)
    dx, dy = _offsets(_pixel_grid(view.width, view.height), view.center)
    theta = np.arctan(np.hypot(dx, dy) / view.f)
    src = lens.project(theta, np.arctan2(dy, dx))
    src[theta > view.theta_limit] = np.nan
    return _remap(fisheye, src)


def visible_source_fraction(lens: EquidistantFisheye, step: int = 4) -> float:
    """Fraction of source pixels that land inside the fisheye frame (content kept by the warp)."""
    pts = _pixel_grid(lens.width, lens.height)[::step, ::step].reshape(-1, 2)
    fx, fy = lens.source_to_fisheye(pts).T
    inside = (fx >= -0.5) & (fx <= lens.width - 0.5) & (fy >= -0.5) & (fy <= lens.height - 0.5)
    return float(inside.mean())


@dataclass(frozen=True)
class KannalaBrandt:
    fx: float
    fy: float
    cx: float
    cy: float
    k: tuple[float, float, float, float]

    @property
    def center(self) -> tuple[float, float]:
        return self.cx, self.cy

    def distortion_ratio(self, theta: np.ndarray) -> np.ndarray:
        """f·θ / r(θ) = θ / θ_d(θ) (→ 1 on the axis); isotropic approximation when fx ≠ fy."""
        theta = np.asarray(theta, dtype=np.float64)
        td = self.distort(theta)
        return np.where(theta > 1e-12, theta / np.where(theta > 1e-12, td, 1.0), 1.0)

    def focal_dtheta_dr(self, theta: np.ndarray) -> np.ndarray:
        """f · dθ/dr = 1 / θ_d′(θ)."""
        return 1.0 / self._distort_derivative(np.asarray(theta, dtype=np.float64))

    def distort(self, theta: np.ndarray) -> np.ndarray:
        k1, k2, k3, k4 = self.k
        t2 = theta * theta
        return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def _distort_derivative(self, theta: np.ndarray) -> np.ndarray:
        k1, k2, k3, k4 = self.k
        t2 = theta * theta
        return 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))

    def project(self, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
        r = self.distort(theta)
        return np.stack([self.cx + self.fx * r * np.cos(phi), self.cy + self.fy * r * np.sin(phi)], axis=-1)

    def unproject(self, xy: np.ndarray, newton_steps: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (…, 2) -> (θ, φ), solving distort(θ) = θ_d with Newton's method."""
        xy = np.asarray(xy, dtype=np.float64)
        mx, my = (xy[..., 0] - self.cx) / self.fx, (xy[..., 1] - self.cy) / self.fy
        theta_d = np.hypot(mx, my)
        theta = theta_d.copy()
        for _ in range(newton_steps):
            theta = theta - (self.distort(theta) - theta_d) / self._distort_derivative(theta)
        return theta, np.arctan2(my, mx)


def transform_box(
    box: tuple[float, float, float, float],
    point_map: PointMap,
    samples_per_edge: int = 16,
    clip_size: tuple[int, int] | None = None,
) -> tuple[float, float, float, float]:
    """Map a box (x0, y0, x1, y1) by sampling its corners and edges; return the bounding box.

    clip_size=(W, H) clips the result to the image. Raises if no sample maps to a finite point.
    """
    x0, y0, x1, y1 = box
    t = np.linspace(0.0, 1.0, samples_per_edge)
    xs, ys = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    pts = np.concatenate(
        [
            np.stack([xs, np.full_like(xs, y0)], -1),
            np.stack([xs, np.full_like(xs, y1)], -1),
            np.stack([np.full_like(ys, x0), ys], -1),
            np.stack([np.full_like(ys, x1), ys], -1),
        ]
    )
    mapped = point_map(pts)
    mapped = mapped[np.all(np.isfinite(mapped), axis=1)]
    if len(mapped) == 0:
        raise ValueError(f"box {box} maps to no finite points")
    (nx0, ny0), (nx1, ny1) = mapped.min(axis=0), mapped.max(axis=0)
    if clip_size is not None:
        w, h = clip_size
        nx0, nx1 = np.clip([nx0, nx1], 0, w - 1)
        ny0, ny1 = np.clip([ny0, ny1], 0, h - 1)
    return float(nx0), float(ny0), float(nx1), float(ny1)


def _offsets(xy: np.ndarray, center: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    xy = np.asarray(xy, dtype=np.float64)
    return xy[..., 0] - center[0], xy[..., 1] - center[1]


def _polar_to_xy(r: np.ndarray, phi: np.ndarray, center: tuple[float, float]) -> np.ndarray:
    return np.stack([center[0] + r * np.cos(phi), center[1] + r * np.sin(phi)], axis=-1)


def _pixel_grid(width: int, height: int) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    return np.stack([xs, ys], axis=-1)


def _remap(image: np.ndarray, src_xy: np.ndarray) -> np.ndarray:
    """Bilinear sampling at src_xy (H, W, 2); NaN or out-of-image samples become black."""
    src = np.nan_to_num(src_xy, nan=-1e6).astype(np.float32)
    return cv2.remap(
        image, src[..., 0], src[..., 1], interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


def _check_size(image: np.ndarray, width: int, height: int) -> None:
    if image.shape[:2] != (height, width):
        raise ValueError(f"image is {image.shape[1]}x{image.shape[0]}, lens expects {width}x{height}")


@dataclass(frozen=True)
class PinholeLens:
    """Ideal pinhole r = f·tan θ (zero distortion); used to test tangent-plane sampling."""

    f: float
    cx: float
    cy: float

    @property
    def center(self) -> tuple[float, float]:
        return self.cx, self.cy

    def unproject(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx, dy = _offsets(xy, self.center)
        return np.arctan(np.hypot(dx, dy) / self.f), np.arctan2(dy, dx)

    def project(self, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """NaN for rays at or beyond 90° (they do not reach the image plane)."""
        theta = np.asarray(theta, dtype=np.float64)
        r = np.where(theta < np.pi / 2, self.f * np.tan(np.minimum(theta, np.pi / 2 - 1e-9)), np.nan)
        return _polar_to_xy(r, phi, self.center)


def sample_image(image: np.ndarray, src_xy: np.ndarray) -> np.ndarray:
    """Bilinear sampling of `image` at src_xy (H, W, 2); NaN or out-of-image samples are black."""
    return _remap(image, src_xy)
