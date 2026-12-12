import numpy as np
import pytest
import torch
from torch import nn

from src.common.stats import bootstrap_statistic_ci
from src.compander.channels import expand_to_channels
from src.compander.criteria import decide
from src.compander.curves import gamma_curve, linear_curve, proposed_curve
from src.compander.evaluate import (
    build_curve_sets,
    centroid_code_lut,
    code_lut,
    curve_l1,
    d1_metrics,
    feature_errors,
    plane_luts,
    predicted_total_distortion,
)
from src.compander.pipeline import aggregate_calibration, calibration_record_stats, eval_record
from src.compander.quantize import decode, encode, fit_centroids, predicted_distortion
from src.compander.records import central_square, code_indices, record_from_srgb, select_files
from src.compander.sensitivity import aggregate_sensitivity, binned_counts, binned_sums, hutchinson_sq_grads

N = 16
CPU = torch.device("cpu")


class TinyEncoder(nn.Module):
    """Stand-in for DINOv2: 14x14 patch embedding + LayerNorm -> (n, 256, 8) tokens."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.patch = nn.Conv2d(3, 8, kernel_size=14, stride=14)
        self.norm = nn.LayerNorm(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.patch(x).flatten(2).transpose(1, 2))


ENCODER = TinyEncoder().eval().requires_grad_(False)


def record(seed: int = 0, h: int = 40, w: int = 60):
    srgb = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    return record_from_srgb(f"img{seed}", srgb, seed=0)


def test_hutchinson_estimates_diag_jtj():
    torch.manual_seed(1)
    a = torch.randn(5, 6)
    gen = torch.Generator().manual_seed(0)
    est = hutchinson_sq_grads(lambda x: a @ x, torch.zeros(6), 4000, gen, (10, 4000))
    torch.testing.assert_close(est[4000], (a * a).sum(0), rtol=0.1, atol=0.0)
    assert set(est) == {10, 4000}
    with pytest.raises(FloatingPointError):
        hutchinson_sq_grads(lambda x: x / 0.0 * x, torch.ones(3), 2, gen, (2,))
    with pytest.raises(ValueError):
        hutchinson_sq_grads(lambda x: x, torch.ones(3), 2, gen, (3,))


def test_binning_and_aggregation():
    values = np.ones((4, 2, 3))
    values[1] *= 2.0
    bins = np.zeros((4, 2, 3), dtype=np.int64)
    bins[:, 0] = 1
    sums = binned_sums(values, bins, 4, share_green=True)
    counts = binned_counts(bins, 4, share_green=True)
    assert set(sums) == {"R", "G", "B"}
    np.testing.assert_allclose(sums["G"], [3 * 2 + 3 * 1, 3 * 2 + 3 * 1, 0, 0])
    np.testing.assert_array_equal(counts["G"], [6, 6, 0, 0])

    s, std, total = aggregate_sensitivity(np.array([[2.0, 0.0], [6.0, 0.0]]), np.array([[1, 0], [2, 0]]))
    np.testing.assert_allclose(s, [8 / 3, 0.0])
    assert std[0] == pytest.approx(np.std([2.0, 3.0], ddof=1)) and np.isnan(std[1])
    np.testing.assert_array_equal(total, [3, 0])


def test_record_codes_and_central_square():
    rec = record()
    codes = code_indices(rec)
    assert rec.levels == (4095,) * 4 and codes.max() <= 4095
    np.testing.assert_allclose(codes / 4095, rec.planes, atol=1e-6)
    assert central_square(np.zeros((4, 20, 30))).shape == (4, 20, 20)
    off_grid = type(rec)(rec.image_id, rec.planes + 0.3 / 4095, rec.wb_rgb, rec.levels)
    with pytest.raises(ValueError):
        code_indices(off_grid)
    split = select_files([f"{i}.jpg" for i in range(20)], 5, 5, seed=0)
    assert not set(split["calibration"]) & set(split["test"])


def test_calibration_stats_and_aggregation():
    stats = [calibration_record_stats(record(s), ENCODER, N, True, (2, 4), seed=s, device=CPU) for s in range(3)]
    keys = set(stats[0])
    assert {"counts_R", "counts_G", "sums_K2_G", "sums_K4_B", "codes_G1"} <= keys
    pixels = 20 * 20  # central square of the 20x30 planes
    assert stats[0]["counts_G"].sum() == 2 * pixels and stats[0]["counts_R"].sum() == pixels
    assert all(np.all(v >= 0) for v in stats[0].values())
    assert stats[0]["sums_K4_R"].sum() > 0
    cal = aggregate_calibration(stats, True, (2, 4))
    assert cal.density["G"].sum() / N == pytest.approx(1.0)
    assert set(cal.sensitivity) == {2, 4} and cal.sensitivity[4]["R"].shape == (N,)
    assert cal.code_counts["B"].sum() == 3 * pixels
    sets = build_curve_sets(cal.sensitivity[4], cal.density, N)
    assert len(sets) == 1 + 3 + 20 + 2
    assert sets["proposed"]["R"] is not sets["proposed"]["G"]


def test_eval_record_identity_zero_and_more_bits_better():
    rec = record(5)
    exact = [np.arange(lvl + 1, dtype=np.float32) / lvl for lvl in rec.levels]
    lin = {"linear": linear_curve(N)}
    lin = {g: lin["linear"] for g in ("R", "G", "B")}
    out = eval_record(
        rec,
        {"exact": exact, "B3": plane_luts(lin, 3, rec.levels, True), "B6": plane_luts(lin, 6, rec.levels, True)},
        ENCODER, CPU, batch_size=2,
    )
    assert out["exact"][0] < 1e-10 and out["exact"][1] < 1e-6
    assert out["B3"][0] > out["B6"][0] > 0


def test_code_lut_matches_quantizer_and_centroids_match_fit():
    curve, level = gamma_curve(0.5, N), 255
    x = np.arange(level + 1) / level
    np.testing.assert_allclose(code_lut(curve, 3, level), decode(encode(x, curve, 3), curve, 3), atol=1e-7)
    counts = np.random.default_rng(0).integers(0, 50, level + 1)
    lut = centroid_code_lut(curve, 3, level, counts)
    expanded = np.repeat(x, counts)
    ref_lut, _ = fit_centroids(expanded, curve, 3)
    np.testing.assert_allclose(lut, ref_lut[encode(x, curve, 3)], atol=1e-6)
    with pytest.raises(ValueError):
        centroid_code_lut(curve, 3, level, counts[:-1])


def test_predicted_total_distortion_shared_green():
    s = {"R": np.ones(N), "G": np.full(N, 2.0), "B": np.full(N, 3.0)}
    p = {g: np.ones(N) for g in s}
    curves = {g: linear_curve(N) for g in s}
    d = predicted_total_distortion(curves, s, p, 4, share_green=True)
    assert d == pytest.approx((1 + 2 * 2 + 3) / 4 * predicted_distortion(linear_curve(N), np.ones(N), np.ones(N), 4))


def test_feature_errors_and_curve_l1():
    ref = torch.randn(1, 5, 4)
    mse, cos = feature_errors(ref, torch.cat([ref, -ref]))
    assert mse[0] == 0 and cos[0] == pytest.approx(0.0, abs=1e-6) and cos[1] == pytest.approx(2.0)
    assert curve_l1(linear_curve(N), linear_curve(N)) == 0
    assert curve_l1(linear_curve(N), gamma_curve(0.5, 4096)) == pytest.approx(1 / 6, abs=1e-3)  # ∫ √x − x


def synthetic_results(gain: float, slope_ratio: float = 4.0, n: int = 40) -> tuple[dict, dict]:
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 1.5, n)
    results: dict = {f"im{i}": {} for i in range(n)}
    predicted = {}
    factors = {"linear": 3.0, "log": 1.5, "gamma": 1.2, "density_only": 1.1, "proposed": 1.2 * (1 - gain)}
    for cv, f in factors.items():
        for b in (3, 4, 5, 6):
            level = f * slope_ratio ** (-b)
            for i in range(n):
                results[f"im{i}"][f"{cv}@B{b}"] = [base[i] * level, 0.1 * base[i] * level]
            predicted[f"{cv}@B{b}"] = 0.9 * level
    return results, predicted


def test_d1_metrics_and_decision():
    results, predicted = synthetic_results(gain=0.25)
    m = d1_metrics(results, [3, 4, 5, 6], predicted, n_resamples=500)
    assert m["best_log_gamma_at_b4"] == "gamma"
    assert m["gain_b4_vs_best_log_gamma"]["point"] == pytest.approx(0.25)
    assert m["theory"]["log2_slope_proposed"]["point"] == pytest.approx(-2.0)
    assert m["theory"]["mse_ratio_3_4"]["point"] == pytest.approx(4.0)
    assert m["theory"]["pearson_predicted_vs_measured"] == pytest.approx(1.0)
    assert m["feature_mse"]["proposed"]["4"]["ci_low"] <= m["feature_mse"]["proposed"]["4"]["point"]
    assert decide(m)[0] == "GO"

    def verdict_for(**kw):
        r, p = synthetic_results(**kw)
        return decide(d1_metrics(r, [3, 4, 5, 6], p, n_resamples=200))

    assert verdict_for(gain=0.05)[0] == "NO-GO"
    assert verdict_for(gain=0.15)[0] == "BORDERLINE"
    verdict, reason = verdict_for(gain=0.3, slope_ratio=2.0)
    assert verdict == "BORDERLINE" and "GO_B fail" in reason


def test_bootstrap_statistic_ci_on_matrix():
    m = np.random.default_rng(0).uniform(1, 2, (50, 3))
    ci = bootstrap_statistic_ci((m,), lambda r: r.mean(axis=(1, 2)), n_resamples=300)
    assert ci.low < ci.point < ci.high and ci.point == pytest.approx(m.mean())


def test_plot_calibration_writes_png(tmp_path):
    from src.compander.plots import plot_calibration

    s = {g: np.linspace(1, 2, N) for g in ("R", "G", "B")}
    curves = {"linear": {g: linear_curve(N) for g in s}, "proposed": {g: proposed_curve(s[g], np.ones(N)) for g in s}}
    path = tmp_path / "plots" / "c.png"
    plot_calibration(s, {g: np.full(N, np.nan) for g in s}, {g: np.ones(N) for g in s}, curves, path)
    assert path.exists() and path.stat().st_size > 1000


def test_expand_to_channels_used_by_plane_luts():
    curves = {"R": linear_curve(N), "G": gamma_curve(0.5, N), "B": linear_curve(N)}
    luts = plane_luts(curves, 4, (255, 255, 255, 255), True)
    np.testing.assert_array_equal(luts[1], luts[2])
    assert expand_to_channels(curves)["G2"] is curves["G"]
