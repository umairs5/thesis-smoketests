import numpy as np
import pytest

from src.lcpf.lens import (
    EquidistantFisheye,
    KannalaBrandt,
    PinholeView,
    default_rectified_view,
    rectify,
    transform_box,
    visible_source_fraction,
    warp_to_fisheye,
)

W, H = 160, 120


def smooth_image(w: int = W, h: int = H) -> np.ndarray:
    """Low-frequency RGB test image (bilinear resampling is near-lossless on it)."""
    ys, xs = np.mgrid[0:h, 0:w] / max(w, h)
    img = np.stack(
        [0.5 + 0.4 * np.sin(2 * np.pi * xs), 0.5 + 0.4 * np.cos(2 * np.pi * ys), 0.5 + 0.3 * np.sin(np.pi * (xs + ys))],
        axis=-1,
    )
    return (img * 255).round().astype(np.uint8)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    err = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0**2 / err))


@pytest.mark.parametrize("framing", ["corner", "contain"])
def test_warp_keeps_azimuth(framing):
    lens = EquidistantFisheye.from_size(W, H, 80.0, framing)
    cx, cy = lens.center
    img = np.zeros((H, W, 3), np.uint8)
    img[int(cy) - 1 : int(cy) + 2, int(cx) - 12 : int(cx) - 9] = 255  # dot left of centre
    fish = warp_to_fisheye(img, lens)
    ys, xs = np.nonzero(fish[..., 0] > 30)
    assert len(xs) and xs.max() < cx and abs(ys.mean() - cy) < 2
    # point maps agree, for every direction
    for angle in np.linspace(-np.pi, np.pi, 13):
        src = np.array([[cx + 20 * np.cos(angle), cy + 20 * np.sin(angle)]])
        out = lens.source_to_fisheye(src)[0] - (cx, cy)
        assert np.arctan2(out[1], out[0]) == pytest.approx(angle, abs=1e-9) or abs(angle) == pytest.approx(np.pi)


def test_theta_at_corner_equals_theta_max():
    lens = EquidistantFisheye.from_size(W, H, 80.0)
    theta, _ = lens.unproject(np.array([[W - 1, H - 1], [0, 0], [W - 1, 0]]))
    assert np.allclose(np.rad2deg(theta), 80.0, atol=0.1)
    # and the source corner maps to the fisheye corner
    assert np.allclose(lens.source_to_fisheye(np.array([[W - 1, H - 1]])), [[W - 1, H - 1]], atol=1e-6)


@pytest.mark.parametrize("framing", ["corner", "contain"])
def test_rectify_of_warp_recovers_centre(framing):
    w, h = 320, 240
    lens = EquidistantFisheye.from_size(w, h, 80.0, framing)
    img = smooth_image(w, h)
    view = PinholeView(w, h, lens.f_src, np.deg2rad(60.0))  # same geometry as the source
    back = rectify(warp_to_fisheye(img, lens), lens, view)
    cx, cy = lens.center
    ys, xs = np.mgrid[0:h, 0:w]
    grid = np.stack([xs, ys], -1).astype(float)
    fx, fy = np.moveaxis(lens.source_to_fisheye(grid), -1, 0)
    kept = (fx > 1) & (fx < w - 2) & (fy > 1) & (fy < h - 2)  # content the warp keeps
    central = kept & (np.hypot(xs - cx, ys - cy) < 0.9 * lens.f_src * np.tan(np.deg2rad(60.0)))
    assert central.sum() > 1000
    assert psnr(back[central], img[central]) > 30.0
    assert back[0, 0].sum() == 0  # beyond the 60° limit is black


def test_default_rectified_view_puts_theta_limit_at_corner():
    lens = EquidistantFisheye.from_size(W, H, 80.0)
    view = default_rectified_view(lens, 60.0)
    r_corner = np.hypot(*view.center)
    assert np.rad2deg(np.arctan(r_corner / view.f)) == pytest.approx(60.0)
    out = rectify(warp_to_fisheye(smooth_image(), lens), lens, view)
    assert out.shape == (H, W, 3) and out[H // 2, W // 2].sum() > 0


def test_framing_content_kept():
    corner = EquidistantFisheye.from_size(640, 480, 80.0, "corner")
    contain = EquidistantFisheye.from_size(640, 480, 80.0, "contain")
    assert visible_source_fraction(corner) == pytest.approx(0.30, abs=0.03)  # spec framing crops a lot
    assert visible_source_fraction(contain) == pytest.approx(1.0, abs=0.01)
    fish = warp_to_fisheye(np.full((480, 640, 3), 200, np.uint8), contain)
    assert fish[0, 0].sum() == 0 and fish[240, 320].sum() > 0  # black corners, filled centre


def test_kannala_brandt_unprojection_inverts_projection():
    kb = KannalaBrandt(300.0, 302.0, 319.5, 239.5, (-0.02, 0.003, -0.0008, 0.0001))
    theta = np.linspace(0.0, np.deg2rad(85.0), 200)
    phi = np.linspace(-np.pi, np.pi, 200)
    t_hat, p_hat = kb.unproject(kb.project(theta, phi))
    assert np.max(np.abs(t_hat - theta)) < 1e-8
    assert np.allclose(np.cos(p_hat[1:]), np.cos(phi[1:])) and np.allclose(np.sin(p_hat[1:]), np.sin(phi[1:]))


def test_kannala_brandt_zero_coefficients_is_equidistant():
    kb = KannalaBrandt(250.0, 250.0, 100.0, 80.0, (0.0, 0.0, 0.0, 0.0))
    theta, _ = kb.unproject(np.array([[100.0 + 250.0 * 0.7, 80.0]]))
    assert theta[0] == pytest.approx(0.7)


def test_transform_box_maps_and_contains_mapped_points():
    lens = EquidistantFisheye.from_size(W, H, 80.0)
    box = (60.0, 40.0, 75.0, 70.0)
    out = transform_box(box, lens.source_to_fisheye)
    centre = lens.source_to_fisheye(np.array([[67.5, 55.0]]))[0]
    assert out[0] <= centre[0] <= out[2] and out[1] <= centre[1] <= out[3]
    # round trip through the inverse map contains the original box
    back = transform_box(out, lens.fisheye_to_source)
    assert back[0] <= box[0] + 1e-6 and back[2] >= box[2] - 1e-6
    clipped = transform_box((-50.0, -50.0, 500.0, 500.0), lambda p: p, clip_size=(W, H))
    assert clipped == (0.0, 0.0, W - 1.0, H - 1.0)
    with pytest.raises(ValueError):
        transform_box(box, lambda p: np.full_like(p, np.nan))


def test_lens_rejects_bad_parameters():
    with pytest.raises(ValueError):
        EquidistantFisheye.from_size(W, H, 95.0)
    with pytest.raises(ValueError):
        EquidistantFisheye.from_size(W, H, 80.0, "stretch")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        warp_to_fisheye(np.zeros((10, 10, 3), np.uint8), EquidistantFisheye.from_size(W, H))
