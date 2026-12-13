import math

import cv2
import numpy as np
import pytest
from PIL import Image

from src.lcpf.conditions import Condition, FisheyeSetup, condition_hooks, condition_image
from src.lcpf.lens import EquidistantFisheye, PinholeLens, warp_to_fisheye
from src.lcpf.tangent import (
    TILE,
    directions,
    pixel_solid_angle,
    processor_size,
    slot_centers,
    slot_rays,
    tangent_basis,
    tangent_mosaic,
)

MIN_PX, MAX_PX = 256 * 28 * 28, 1280 * 28 * 28
SETUP = FisheyeSetup(80.0, "contain", 60.0, MIN_PX, MAX_PX)


def ramp_image(h: int, w: int) -> np.ndarray:
    """Red grows to the right, green grows downward: any flip or 90° rotation is detectable."""
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([xx * 255 / (w - 1), yy * 255 / (h - 1), np.full_like(xx, 80)], -1).astype(np.uint8)


@pytest.mark.parametrize("h,w", [(480, 640), (333, 517), (1000, 1500), (45, 70)])
def test_mosaic_size_and_token_grid_equal_condition_b(h, w):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    proc = Qwen2VLImageProcessor(min_pixels=MIN_PX, max_pixels=MAX_PX)
    src = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)
    grids = {}
    for name, pixels in (("B", "fisheye"), ("G_grid", "tangent_grid"), ("G_esa", "tangent_esa")):
        img = condition_image(src, Condition(name, pixels), SETUP)
        if name != "B":
            assert img.shape == (*processor_size(h, w, MIN_PX, MAX_PX), 3) and img.dtype == np.uint8
            assert img.shape[0] % TILE == 0 and img.shape[1] % TILE == 0
        grids[name] = proc(images=[Image.fromarray(img)], return_tensors="pt")["image_grid_thw"].tolist()
    assert grids["B"] == grids["G_grid"] == grids["G_esa"]


def test_processor_size_is_a_fixed_point():
    for h, w in [(480, 640), (812, 1204), (364, 560)]:
        hh, ww = processor_size(h, w, MIN_PX, MAX_PX)
        assert processor_size(hh, ww, MIN_PX, MAX_PX) == (hh, ww)


def test_pinhole_centre_tile_is_exact_and_axes_are_not_flipped():
    h, w = 252, 308  # 9 x 11 slots: the centre slot sits exactly on the optical axis
    img = ramp_image(h, w)
    lens = PinholeLens(200.0, (w - 1) / 2, (h - 1) / 2)
    m = tangent_mosaic(img, lens, (w, h), "grid", math.radians(80))
    assert m.shape == img.shape and not np.isnan(m.astype(float)).any()
    np.testing.assert_array_equal(m[4 * TILE:5 * TILE, 5 * TILE:6 * TILE], img[4 * TILE:5 * TILE, 5 * TILE:6 * TILE])
    for r in range(h // TILE):  # every tile: red increases left -> right, green top -> bottom
        for c in range(w // TILE):
            t = m[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE].astype(float)
            assert np.median(np.diff(t[..., 0], axis=1)) > 0 and np.median(np.diff(t[..., 1], axis=0)) > 0
    # off-centre tiles stay close to the original on a zero-distortion lens (small tangent-plane tilt)
    assert np.abs(m.astype(float) - img.astype(float)).mean() < 6.0


def test_tangent_basis_has_no_roll_and_is_continuous():
    lens = EquidistantFisheye.from_size(644, 476, 80.0, "contain")
    centres = slot_centers(17, 23, (644, 476), (644, 476))
    rays, _ = slot_rays(lens, centres, "grid", lens.theta_max, 1.0)
    e_x, e_y = tangent_basis(rays)
    np.testing.assert_allclose(np.einsum("...i,...i", e_x, rays), 0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("...i,...i", e_y, rays), 0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(e_x, axis=-1), 1, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(e_y, axis=-1), 1, atol=1e-12)
    assert np.all(e_x[..., 1] == 0)  # horizontal: no roll
    assert np.all(e_y[..., 1] > 0)  # "down" stays down
    dot_x = np.einsum("...i,...i", e_x[:, 1:], e_x[:, :-1])
    dot_y = np.einsum("...i,...i", e_y[1:], e_y[:-1])
    assert dot_x.min() > 0.9 and dot_y.min() > 0.9  # neighbours never flip, black corners included
    # Inside the content (θ <= θ_max) neighbouring frames differ by < 20°: with e_x kept horizontal, yaw changes
    # fastest for steep rays near the top/bottom of the cap (~19° between adjacent slots at θ ≈ 74°).
    content = np.arccos(rays[..., 2]) <= lens.theta_max
    assert dot_x[content[:, 1:] & content[:, :-1]].min() > math.cos(math.radians(20))
    assert dot_y[content[1:] & content[:-1]].min() > math.cos(math.radians(20))
    ex0, ey0 = tangent_basis(np.array([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(ex0, [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(ey0, [0, 1, 0], atol=1e-12)


def test_pixel_solid_angle_matches_closed_forms():
    fish = EquidistantFisheye.from_size(640, 480, 80.0, "contain")
    pin = PinholeLens(300.0, 319.5, 239.5)
    xy = np.array([[319.5 + 150, 239.5 + 40], [319.5 - 20, 239.5 + 200]])
    th_f, _ = fish.unproject(xy)
    np.testing.assert_allclose(pixel_solid_angle(fish, xy), np.sin(th_f) / (th_f * fish.f_fish**2), rtol=1e-4)
    th_p, _ = pin.unproject(xy)
    np.testing.assert_allclose(pixel_solid_angle(pin, xy), np.cos(th_p) ** 3 / pin.f**2, rtol=1e-4)


def test_esa_layout_gives_equal_solid_angle_per_slot():
    lens = EquidistantFisheye.from_size(640, 480, 80.0, "contain")
    r_max = lens.f_fish * lens.theta_max
    g = np.linspace(-r_max, r_max, 801)  # dense square around the cap
    xx, yy = np.meshgrid(g + lens.center[0], g + lens.center[1])
    rays, pitch = slot_rays(lens, np.stack([xx, yy], -1), "esa", lens.theta_max, 1.0)
    theta = np.arccos(rays[..., 2])
    inside = theta <= lens.theta_max + 1e-9
    for t in (math.radians(30), math.radians(60)):
        frac = (theta[inside] <= t).mean()
        assert frac == pytest.approx((1 - math.cos(t)) / (1 - math.cos(lens.theta_max)), abs=0.01)
    assert np.ptp(pitch) == 0  # equal solid angle -> one pitch for every slot
    # the cap's outer radius is preserved: θ(R_max) = θ_max along every axis
    edge, _ = slot_rays(lens, np.array([[lens.center[0] + r_max, lens.center[1]]]), "esa", lens.theta_max, 1.0)
    assert math.acos(edge[0, 2]) == pytest.approx(lens.theta_max, abs=1e-9)


def test_esa_moves_tokens_towards_the_centre_relative_to_the_equidistant_grid():
    """Equidistant fisheye already samples the periphery more densely per steradian (θ/sinθ ≈ 1.42 at 80°),
    so an equal-solid-angle layout gives the 60-80° band fewer slots than the pixel grid, not more."""
    lens = EquidistantFisheye.from_size(640, 480, 80.0, "contain")
    oh, ow = processor_size(480, 640, MIN_PX, MAX_PX)
    centres = slot_centers(oh // TILE, ow // TILE, (ow, oh), (640, 480))
    th = {lay: np.degrees(np.arccos(slot_rays(lens, centres, lay, lens.theta_max, 640 / ow)[0][..., 2])) for lay in ("grid", "esa")}
    band = {lay: int(((t > 60) & (t <= 80)).sum()) for lay, t in th.items()}
    centre = {lay: int((t <= 30).sum()) for lay, t in th.items()}
    assert band["esa"] < band["grid"] and centre["esa"] > centre["grid"]


def test_grid_mosaic_straightens_lines_locally():
    h, w = 480, 640
    src = np.full((h, w, 3), 255, np.uint8)
    for x in (80, 560):
        src[:, x - 2:x + 3] = 0
    lens = EquidistantFisheye.from_size(w, h, 80.0, "contain")
    fisheye = warp_to_fisheye(src, lens)
    oh, ow = processor_size(h, w, MIN_PX, MAX_PX)

    def curvature(img: np.ndarray) -> float:
        out = []
        for r in range(oh // TILE):
            for c in range(ow // TILE):
                t = 255 - img[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE, 0].astype(float)
                rows = [i for i in range(TILE) if t[i].max() > 120 and t[i].sum() < 255 * 10]
                if len(rows) >= 20:
                    xs = [np.sum(np.arange(TILE) * t[i]) / t[i].sum() for i in rows]
                    out.append(abs(np.polyfit(rows, xs, 2)[0]))
        assert out, "no tile crosses the lines"
        return float(np.mean(out))

    raw = cv2.resize(fisheye, (ow, oh), interpolation=cv2.INTER_LINEAR)
    assert curvature(tangent_mosaic(fisheye, lens, (ow, oh), "grid", lens.theta_max)) < 0.2 * curvature(raw)


def test_tangent_conditions():
    g = Condition.from_config("G", {"pixels": "tangent_grid"})
    h = Condition.from_config("H", {"pixels": "tangent_grid", "k": 1.5, "target": "both"})
    assert not g.is_lcpf and h.is_lcpf
    assert Condition.from_config("E", {"pixels": "tangent_esa"}).pixels == "tangent_esa"
    hooks = condition_hooks(h, (644, 476), SETUP)
    assert hooks["vit"] is not None and hooks["llm"] is not None
    assert condition_hooks(g, (644, 476), SETUP) == {"vit": None, "llm": None}
    with pytest.raises(ValueError, match="min_pixels"):
        condition_image(np.zeros((48, 64, 3), np.uint8), g, FisheyeSetup(80.0, "contain", 60.0))
    with pytest.raises(ValueError):
        Condition.from_config("x", {"pixels": "rectified", "k": 1.5})
    assert directions(np.array(0.0), np.array(0.3)).tolist() == [0.0, 0.0, 1.0]
