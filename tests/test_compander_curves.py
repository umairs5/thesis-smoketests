import numpy as np
import pytest

from src.compander.channels import expand_to_channels, group_values
from src.compander.curves import (
    GAMMAS,
    LOG_MUS,
    Curve,
    curve_from_slopes,
    density_from_counts,
    density_only_curve,
    gamma_curve,
    histogram_counts,
    linear_curve,
    log_curve,
    proposed_curve,
)
from src.compander.quantize import (
    decode,
    encode,
    fit_centroids,
    mse,
    n_levels,
    predicted_distortion,
    quantize_planes,
)

N = 64
RNG = np.random.default_rng(0)
SKEWED_P = density_from_counts(histogram_counts(RNG.beta(0.7, 4.0, 200_000), N))
BUMPY_S = 1.0 + 5.0 * np.exp(-((np.arange(N) - 10) / 6.0) ** 2)


def all_curves() -> list[Curve]:
    return [
        linear_curve(N),
        *(log_curve(mu, N) for mu in LOG_MUS),
        *(gamma_curve(g, N) for g in GAMMAS),
        density_only_curve(SKEWED_P),
        proposed_curve(BUMPY_S, SKEWED_P),
        proposed_curve(np.r_[np.zeros(N // 2), np.ones(N // 2)], np.ones(N)),  # eps floor active
    ]


@pytest.mark.parametrize("curve", all_curves(), ids=lambda c: f"{c.name}{c.params}")
def test_monotone_and_endpoints(curve):
    x = np.linspace(0, 1, 10_001)
    g = curve(x)
    assert g[0] == 0.0 and g[-1] == 1.0
    assert np.all(np.diff(curve.y) > 0)
    assert np.all(np.diff(g) >= 0)
    assert np.allclose(curve.inverse(g), x, atol=1e-9)


@pytest.mark.parametrize("curve", all_curves(), ids=lambda c: f"{c.name}{c.params}")
@pytest.mark.parametrize("bits", [3, 4, 6])
def test_round_trip_within_half_step(curve, bits):
    x = RNG.uniform(0, 1, 50_000)
    x_hat = decode(encode(x, curve, bits), curve, bits)
    half_step = 0.5 / n_levels(bits)
    assert np.max(np.abs(curve(x_hat) - curve(x))) <= half_step + 1e-12  # half a code step in g
    if curve.name == "linear":
        assert np.max(np.abs(x_hat - x)) <= half_step + 1e-12


def test_uniform_sensitivity_and_density_give_linear_curve():
    assert np.allclose(proposed_curve(np.ones(N), np.ones(N)).y, linear_curve(N).y, atol=1e-15)
    assert np.allclose(density_only_curve(np.ones(N)).y, linear_curve(N).y, atol=1e-15)
    assert np.allclose(proposed_curve(np.full(N, 7.0), np.full(N, 0.3)).y, linear_curve(N).y, atol=1e-15)


@pytest.mark.parametrize("bits", [3, 4, 6, 8])
def test_measured_mse_on_uniform_data_is_step_squared_over_12(bits):
    x = np.random.default_rng(1).uniform(0, 1, 1_000_000)
    curve = linear_curve(N)
    step = 1.0 / n_levels(bits)
    measured = mse(x, decode(encode(x, curve, bits), curve, bits))
    assert measured == pytest.approx(step**2 / 12, rel=0.05)


def test_predicted_distortion_linear_uniform_closed_form():
    for bits in (3, 4, 5, 6):
        assert predicted_distortion(linear_curve(N), np.ones(N), np.ones(N), bits) == pytest.approx(
            1 / (12 * 4**bits)
        )


@pytest.mark.parametrize(
    "make_curve",
    [lambda p: gamma_curve(0.5, N), lambda p: log_curve(100.0, N), density_only_curve],
    ids=["gamma", "log", "density_only"],
)
def test_predicted_matches_measured_in_high_resolution_regime(make_curve):
    # S = 1, p = histogram of the data; at B = 10 the high-resolution formula should hold.
    # The curve must be built from the same p used in the prediction: bins empty in p get
    # ~0 slope, and data falling there would break the high-resolution assumption.
    bits = 10
    x = np.random.default_rng(2).beta(0.7, 4.0, 1_000_000)
    p = density_from_counts(histogram_counts(x, N))
    curve = make_curve(p)
    measured = mse(x, decode(encode(x, curve, bits), curve, bits))
    predicted = predicted_distortion(curve, np.ones(N), p, bits) * (2**bits / n_levels(bits)) ** 2
    assert measured == pytest.approx(predicted, rel=0.05)


def test_proposed_beats_density_only_on_its_own_objective():
    bits = 4
    d_prop = predicted_distortion(proposed_curve(BUMPY_S, SKEWED_P), BUMPY_S, SKEWED_P, bits)
    d_dens = predicted_distortion(density_only_curve(SKEWED_P), BUMPY_S, SKEWED_P, bits)
    d_lin = predicted_distortion(linear_curve(N), BUMPY_S, SKEWED_P, bits)
    assert d_prop < d_dens < d_lin


def test_curve_from_slopes_floors_zero_slopes():
    c = curve_from_slopes("t", np.r_[np.zeros(4), np.ones(4)], eps=1e-8)
    assert np.all(c.slopes > 0)
    # slopes scaled to mean 1 -> [0]*4 + [2]*4, then zeros floored at eps
    assert c(0.5) == pytest.approx(4e-8 / (8 + 4e-8), rel=1e-6)


@pytest.mark.parametrize(
    "bad", [np.zeros(4), np.array([1.0, -1.0]), np.array([1.0, np.nan]), np.ones((2, 2))]
)
def test_curve_from_slopes_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        curve_from_slopes("t", bad)


def test_curve_validation():
    with pytest.raises(ValueError):
        Curve("t", np.array([0.0, 0.5, 0.5, 1.0]))
    with pytest.raises(ValueError):
        Curve("t", np.array([0.1, 1.0]))


def test_encode_rejects_out_of_range_input():
    with pytest.raises(ValueError):
        encode(np.array([0.5, 1.01]), linear_curve(N), 4)


def test_centroid_decoder_not_worse_than_inverse_on_calibration_data():
    x = np.random.default_rng(3).beta(0.7, 4.0, 200_000)
    curve, bits = gamma_curve(0.4, N), 3
    lut, counts = fit_centroids(x, curve, bits)
    q = encode(x, curve, bits)
    assert mse(x, lut[q]) <= mse(x, decode(q, curve, bits))
    assert counts.sum() == x.size and len(lut) == 2**bits


def test_histogram_density_integrates_to_one_and_checks_range():
    p = density_from_counts(histogram_counts(np.r_[0.0, 0.2, 1.0, 1.0], 4))
    assert p.sum() / 4 == pytest.approx(1.0)
    assert p[-1] == pytest.approx(2.0)  # x = 1.0 falls in the last bin
    with pytest.raises(ValueError):
        histogram_counts(np.array([-0.1, 0.5]), 4)


def test_shared_green_groups_and_quantize_planes():
    planes = np.random.default_rng(4).uniform(0, 1, (4, 8, 6)).astype(np.float32)
    vals = group_values(planes, share_green=True)
    assert set(vals) == {"R", "G", "B"} and vals["G"].size == 2 * 48
    assert set(group_values(planes, share_green=False)) == {"R", "G1", "G2", "B"}

    curves = expand_to_channels({"R": linear_curve(N), "G": gamma_curve(0.5, N), "B": log_curve(10.0, N)})
    assert curves["G1"] is curves["G2"]
    out = quantize_planes(planes, curves, 4)
    assert out.shape == planes.shape and out.dtype == np.float32
    np.testing.assert_allclose(out[1], decode(encode(planes[1], curves["G1"], 4), curves["G1"], 4), atol=1e-6)
    with pytest.raises(KeyError):
        expand_to_channels({"R": linear_curve(N), "B": linear_curve(N)})
