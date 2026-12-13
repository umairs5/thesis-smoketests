import math

import numpy as np
import pytest

from src.lcpf.lens import EquidistantFisheye, KannalaBrandt
from src.lcpf.positions import (
    default_field,
    lcpf_field,
    merge_positions,
    mirror_w_field,
    patch_centers,
    rho_k,
)

GH, GW = 16, 24
SIZE = (GW * 14, GH * 14)  # image already at the processor's size (scale 1)


def lens(size=SIZE, framing="corner") -> EquidistantFisheye:
    return EquidistantFisheye.from_size(size[0], size[1], 80.0, framing)


@pytest.mark.parametrize("size", [SIZE, (640, 427), (1000, 700)])
def test_k_infinity_reproduces_default_grid_exactly(size):
    f = lcpf_field(GH, GW, lens(size), size, math.inf)
    d = default_field(GH, GW)
    assert f.scale == 1.0
    np.testing.assert_array_equal(f.vit, d.vit)  # bit-exact, so the hooked model equals the stock one
    np.testing.assert_array_equal(f.llm, d.llm)


def test_merge_positions_of_default_is_default_llm_grid():
    np.testing.assert_array_equal(merge_positions(default_field(GH, GW).vit), default_field(GH, GW).llm)


def test_mirror_w():
    m = mirror_w_field(GH, GW)
    assert m.vit[3, 0, 1] == GW - 1 and m.vit[3, GW - 1, 1] == 0
    np.testing.assert_array_equal(m.vit[..., 0], default_field(GH, GW).vit[..., 0])
    assert m.llm[0, 0, 1] == GW // 2 - 1


@pytest.mark.parametrize("k", [1.0, 1.1, 2.0, 5.0])
def test_lcpf_preserves_azimuth_and_order_and_mean_area(k):
    f = lcpf_field(GH, GW, lens(), SIZE, k)
    c = np.array([(GH - 1) / 2, (GW - 1) / 2])
    d = default_field(GH, GW).vit - c
    q = f.vit - c
    np.testing.assert_allclose(np.arctan2(q[..., 0], q[..., 1]), np.arctan2(d[..., 0], d[..., 1]), atol=1e-9)
    # radial order preserved: larger default radius -> larger LCPF radius
    rd, rq = np.hypot(*np.moveaxis(d, -1, 0)).ravel(), np.hypot(*np.moveaxis(q, -1, 0)).ravel()
    order = np.argsort(rd)
    assert np.all(np.diff(rq[order]) >= -1e-9)
    # s normalises the mean local area scale to the default grid's (discrete Jacobian check)
    dh_i, dh_j = np.gradient(f.vit[..., 0])
    dw_i, dw_j = np.gradient(f.vit[..., 1])
    det = np.abs(dh_i * dw_j - dh_j * dw_i)
    assert np.mean(np.sqrt(det)) == pytest.approx(1.0, rel=0.05)
    # pinhole-like k stretches the periphery relative to the centre
    if k < 5:
        centre = np.hypot(*(q[GH // 2, GW // 2 + 1] - q[GH // 2, GW // 2]))
        edge = np.hypot(*(q[GH // 2, GW - 1] - q[GH // 2, GW - 2]))
        assert edge > centre


def test_round_ids_gives_integers():
    f = lcpf_field(GH, GW, lens(), SIZE, 2.0, round_ids=True)
    assert np.all(f.vit == np.rint(f.vit)) and np.all(f.llm == np.rint(f.llm))


def test_kannala_brandt_with_zero_coefficients_equals_equidistant():
    eq = lens()
    kb = KannalaBrandt(eq.f_fish, eq.f_fish, *eq.center, (0.0, 0.0, 0.0, 0.0))
    np.testing.assert_allclose(lcpf_field(GH, GW, kb, SIZE, 2.0).vit, lcpf_field(GH, GW, eq, SIZE, 2.0).vit, atol=1e-9)


def test_theta_limit_saturates_black_corners():
    contain = lens(framing="contain")  # corners lie beyond the image circle (θ > 90° there)
    with pytest.raises(ValueError):
        lcpf_field(GH, GW, contain, SIZE, 1.1)
    f = lcpf_field(GH, GW, contain, SIZE, 1.1, theta_limit=contain.theta_max)
    assert np.all(np.isfinite(f.vit)) and np.isfinite(f.scale)


def test_patch_centers_invert_the_processor_resize():
    xy = patch_centers(2, 2, (56, 56))  # 2x2 grid of 14 px patches on a 28 px image scaled 0.5
    np.testing.assert_allclose(xy[0, 0], [13.5, 13.5])  # centre of the first 28x28 block
    np.testing.assert_allclose(xy[1, 1], [41.5, 41.5])


def test_rho_k_limits_and_validation():
    t = np.linspace(0, 1.2, 7)
    np.testing.assert_allclose(rho_k(t, math.inf), t)
    np.testing.assert_allclose(rho_k(t, 1e6), t, atol=1e-9)
    np.testing.assert_allclose(rho_k(t, 1.0), np.tan(t))
    with pytest.raises(ValueError):
        rho_k(t, 0.5)
    with pytest.raises(ValueError):
        default_field(3, 4)


def test_fishrope_field_is_literal_polar_angles():
    from src.lcpf.positions import default_grid, fishrope_field, patch_centers

    lens = EquidistantFisheye.from_size(280, 196, 80.0, "contain")
    f = fishrope_field(14, 20, lens, (280, 196))
    xy = patch_centers(14, 20, (280, 196))
    theta, phi = lens.unproject(xy)
    np.testing.assert_array_equal(f.vit[..., 0], theta)  # θ in radians, unscaled
    np.testing.assert_array_equal(f.vit[..., 1], np.arctan2(xy[..., 1] - lens.center[1], xy[..., 0] - lens.center[0]))
    assert f.vit[..., 0].min() < 0.2 and np.abs(f.vit[..., 1]).max() <= math.pi  # even grid: no patch on the axis
    # contain framing: the black frame corners lie beyond the image circle (θ > 90°), used as computed
    assert f.vit[0, 0, 0] > math.pi / 2
    # left-of-centre patches on the middle rows sit near the ±π wrap (kept literally, as in the paper)
    assert f.vit[6, 0, 1] < -3.0 and f.vit[7, 0, 1] > 3.0  # image y points down: the row above the centre has φ ≈ −π
    np.testing.assert_array_equal(f.llm, default_grid(7, 10))  # LLM ids stay default
    assert not np.allclose(f.vit, default_grid(14, 20))
