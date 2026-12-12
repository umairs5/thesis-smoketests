import numpy as np
import pytest
import torch

from src.compander.isp import (
    DINO_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    isp_dinov2,
    planes_to_rgb,
    render_rgb,
    resize_center_crop,
)
from src.compander.raw import pack_bayer, plane_color_indices, wb_from_camera
from src.compander.unprocess import (
    inverse_smoothstep,
    mosaic_rggb,
    smoothstep,
    unprocess,
)

RGBG = b"RGBG"
# rawpy-style patterns: color indices into 'RGBG' (3 = second green)
PATTERNS = {
    "RGGB": np.array([[0, 1], [3, 2]]),
    "BGGR": np.array([[2, 3], [1, 0]]),
    "GRBG": np.array([[1, 0], [2, 3]]),
    "GBRG": np.array([[1, 2], [0, 3]]),
}


def mosaic_from_values(pattern: np.ndarray, values: dict[int, int], h: int = 6, w: int = 8) -> np.ndarray:
    raw = np.zeros((h, w), dtype=np.uint16)
    for dy in range(2):
        for dx in range(2):
            raw[dy::2, dx::2] = values[int(pattern[dy, dx])]
    return raw


@pytest.mark.parametrize("name", PATTERNS)
def test_pack_bayer_uses_raw_pattern(name):
    pattern = PATTERNS[name]
    # color index -> DN; black 100, white 1100 => normalised = (DN - 100) / 1000
    raw = mosaic_from_values(pattern, {0: 300, 1: 500, 3: 600, 2: 900})
    planes, blacks = pack_bayer(raw, pattern, RGBG, [100, 100, 100, 100], 1100)
    assert planes.shape == (4, 3, 4)
    r, g1, g2, b = (float(p.mean()) for p in planes)
    assert r == pytest.approx(0.2) and b == pytest.approx(0.8)
    assert {round(g1, 6), round(g2, 6)} == {0.4, 0.5}
    assert blacks == (100, 100, 100, 100)


def test_pack_bayer_per_channel_black_levels_clip_and_odd_dims():
    pattern = PATTERNS["RGGB"]
    raw = mosaic_from_values(pattern, {0: 50, 1: 2000, 3: 300, 2: 1100}, h=7, w=9)
    planes, blacks = pack_bayer(raw, pattern, RGBG, [100, 200, 300, 400], 1100)
    assert planes.shape == (4, 3, 4)
    assert planes[0].max() == 0.0  # below black -> 0
    assert planes[1].min() == 1.0  # above white -> 1
    assert planes[2].max() == 0.0  # G2 uses black[3]... index 3 -> 400 > 300
    assert planes[3].mean() == pytest.approx((1100 - 300) / (1100 - 300))
    assert blacks == (100, 200, 400, 300)


def test_g1_is_first_green_in_raster_order_even_with_duplicate_indices():
    layout = plane_color_indices(np.array([[0, 1], [1, 2]]), b"RGBG")
    assert layout["G1"][:2] == (0, 1) and layout["G2"][:2] == (1, 0)


def test_non_bayer_pattern_rejected():
    with pytest.raises(ValueError):
        plane_color_indices(np.array([[0, 0], [1, 2]]), RGBG)


def test_wb_from_camera_normalises_to_green():
    np.testing.assert_allclose(wb_from_camera([2.0, 1.0, 1.5, 0.0], RGBG), [2.0, 1.0, 1.5])
    np.testing.assert_allclose(wb_from_camera([4.0, 2.0, 3.0, 2.0], RGBG), [2.0, 1.0, 1.5])
    with pytest.raises(ValueError):
        wb_from_camera([0.0, 0.0, 0.0, 0.0], RGBG)


def test_isp_gradients_are_finite():
    torch.manual_seed(0)
    planes = torch.rand(4, 60, 90, dtype=torch.float32)
    planes[:, :5] = 0.0  # dark pixels hit the gamma floor
    planes[:, -5:] = 1.0  # saturated pixels hit the clip
    planes.requires_grad_(True)
    out = isp_dinov2(planes, torch.tensor([2.0, 1.0, 1.6]))
    assert out.shape == (3, DINO_SIZE, DINO_SIZE)
    (grad,) = torch.autograd.grad((out * torch.randn_like(out)).sum(), planes)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_isp_batched_matches_unbatched():
    planes = torch.rand(2, 4, 40, 50)
    wb = torch.tensor([[2.0, 1.0, 1.5], [1.8, 1.0, 1.4]])
    batched = isp_dinov2(planes, wb)
    single = torch.stack([isp_dinov2(planes[i], wb[i]) for i in range(2)])
    torch.testing.assert_close(batched, single)


def test_isp_steps_on_constant_image():
    planes = torch.full((4, 30, 40), 0.25)
    planes[1], planes[2] = 0.2, 0.4  # G = mean = 0.3
    rgb = planes_to_rgb(planes)
    assert torch.allclose(rgb[1], torch.full_like(rgb[1], 0.3))
    out = render_rgb(planes, torch.tensor([2.0, 1.0, 5.0]))
    expected = torch.tensor([0.5, 0.3, 1.0]) ** (1 / 2.2)  # B: 0.25 * 5 clipped to 1
    torch.testing.assert_close(out[:, 0, 0], expected)
    normed = isp_dinov2(planes, torch.tensor([2.0, 1.0, 5.0]))
    mean, std = torch.tensor(IMAGENET_MEAN), torch.tensor(IMAGENET_STD)
    torch.testing.assert_close(normed[:, 100, 100], (expected - mean) / std)


def test_resize_center_crop_shapes():
    assert resize_center_crop(torch.rand(3, 100, 300)).shape == (3, 224, 224)
    assert resize_center_crop(torch.rand(2, 3, 300, 100)).shape == (2, 3, 224, 224)


def test_inverse_smoothstep_inverts():
    x = np.linspace(0, 1, 101)
    np.testing.assert_allclose(inverse_smoothstep(smoothstep(x)), x, atol=1e-9)


def test_mosaic_rggb_layout():
    img = np.zeros((4, 6, 3))
    img[..., 0], img[..., 1], img[..., 2] = 1.0, 2.0, 3.0
    planes = mosaic_rggb(img)
    assert planes.shape == (4, 2, 3)
    assert [float(p.mean()) for p in planes] == [1.0, 2.0, 2.0, 3.0]


def test_unprocess_range_bits_and_determinism():
    srgb = np.random.default_rng(0).uniform(0, 1, (32, 48, 3))
    a = unprocess(srgb, np.random.default_rng(7), noise=True)
    b = unprocess(srgb, np.random.default_rng(7), noise=True)
    assert a.planes.shape == (4, 16, 24) and a.planes.dtype == np.float32
    assert a.planes.min() >= 0.0 and a.planes.max() <= 1.0
    np.testing.assert_array_equal(a.planes, b.planes)
    codes = a.planes * 4095
    np.testing.assert_allclose(codes, np.rint(codes), atol=1e-3)  # on the 12-bit grid
    assert 1.9 <= a.wb_rgb[0] <= 2.4 and a.wb_rgb[1] == 1.0 and 1.5 <= a.wb_rgb[2] <= 1.9
    np.testing.assert_allclose(a.rgb2cam.sum(axis=1), 1.0)


def test_unprocess_rejects_bad_input():
    with pytest.raises(ValueError):
        unprocess(np.full((4, 4, 3), 1.5), np.random.default_rng(0))
