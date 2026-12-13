import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.compander.curves import SLOPE_EPS, proposed_curve
from src.compander.diagnostics import (
    curve_inverse_torch,
    curve_torch,
    floored_bins,
    octave_regions,
    region_lut,
    subtractive_dither,
    summarize_attribution,
    passthrough_lut,
    proposed_floored_bins,
    summarize_diagnostics,
    unclipped_floored_share,
)
from src.compander.evaluate import code_lut

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def test_floored_bins_match_curve_construction():
    s = np.array([1.0, 2.0, 0.0, 0.0])
    p = np.array([1.0, 1.0, 1.0, 0.0])
    fl = proposed_floored_bins(s, p)
    assert fl.tolist() == [False, False, True, True]
    slopes = proposed_curve(s, p).slopes
    assert np.all(slopes[fl] < 1e-6) and np.all(slopes[~fl] > 0.1)
    assert floored_bins(np.array([1.0, SLOPE_EPS * 0.5])).tolist() == [False, True]


def test_passthrough_lut_only_changes_floored_codes():
    curve = proposed_curve(np.array([1.0, 1.0, 0.0, 0.0]), np.ones(4))
    level = 15
    lut = code_lut(curve, 3, level)
    fl = np.array([False, False, True, True])
    out = passthrough_lut(lut, level, 4, fl)
    codes = np.arange(level + 1)
    upper = codes * 4 // level >= 2
    np.testing.assert_array_equal(out[~upper], lut[~upper])
    np.testing.assert_allclose(out[upper], codes[upper] / level, rtol=1e-6)
    assert np.abs(lut[upper] - codes[upper] / level).max() > 0.1  # the floor really was coarse


def test_unclipped_floored_share():
    fl = np.array([False, False, True, True])
    codes = np.array([0, 3, 9, 12, 15])  # x = 0, .2, .6, .8, 1 -> bins 0, 0, 2, 3, 3
    assert unclipped_floored_share(codes, 15, 4, fl, gain=2.0) == 0.0  # all floored pixels clip
    assert unclipped_floored_share(codes, 15, 4, fl, gain=1.5) == pytest.approx(1 / 5)  # 0.6 * 1.5 < 1
    assert unclipped_floored_share(codes, 15, 4, fl, gain=1.0) == pytest.approx(2 / 5)


def test_summarize_attributes_excess_to_affected_images():
    per_image = {
        "a": {"wb": [2.0, 1.0, 1.5], "unclipped_floored_share": {"R": 0.0, "G1": 0.0, "G2": 0.0, "B": 0.0}, "proposed_passthrough@B6": [1.0, 0]},
        "b": {"wb": [1.5, 1.0, 1.2], "unclipped_floored_share": {"R": 0.1, "G1": 0.0, "G2": 0.0, "B": 0.0}, "proposed_passthrough@B6": [1.0, 0]},
    }
    test_results = {
        "a": {"proposed@B6": [1.0, 0], "log@B6": [1.0, 0], "gamma@B6": [2.0, 0]},
        "b": {"proposed@B6": [5.0, 0], "log@B6": [1.0, 0], "gamma@B6": [2.0, 0]},
    }
    s = summarize_diagnostics(per_image, test_results, [6])
    assert s["n_images_with_unclipped_floored_pixels"] == 1
    assert s["fraction_of_proposed_mse_b6_from_those_images"] == pytest.approx(5 / 6)
    assert s["mean_proposed_minus_log_b6"] == {"with_unclipped_floored_pixels": 4.0, "without": 0.0}
    assert s["mean_feature_mse"]["6"] == {"proposed": 3.0, "proposed_passthrough": 1.0, "log": 1.0, "gamma": 2.0}
    assert s["wb_gain_quantiles_r_b"]["min"] == [1.5, 1.2]
    with pytest.raises(KeyError):
        summarize_diagnostics(per_image, {"a": test_results["a"]}, [6])


@pytest.fixture
def dry_run(tmp_path, monkeypatch):
    """A finished notebook 01 run dir (CPU, synthetic COCO, stand-in encoder) + record loader + encoder."""
    import build_notebooks as bn

    import src.compander.records as records
    import src.compander.sensitivity as sensitivity
    from tests.test_notebook01_dry_run import FakeDino, run_cells

    coco = tmp_path / "coco" / "val2017"
    coco.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(6):
        Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(coco / f"{i:012d}.jpg")
    monkeypatch.setattr(records, "fetch_coco_val2017", lambda zip_dir, extract_dir: coco)
    model = FakeDino().eval().requires_grad_(False)
    monkeypatch.setattr(sensitivity, "load_dinov2", lambda device, name=None: model)
    spec = next(s for s in bn.SPECS if s.filename.startswith("01_"))
    config = {**spec.exp_config, "data_source": "synthetic_coco", "n_calibration": 3, "n_test": 3,
              "n_bins": 16, "probe_checkpoints": [2, 4], "k_main": 2, "n_bootstrap": 100}
    run_dir = tmp_path / "run"
    try:
        run_cells(spec, {"EXP": spec.exp, "EXP_CONFIG": config, "SEED": 0, "RUN_DIR": run_dir, "METRICS": {}, "ENV": {}})
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True

    def load(i: str):
        return records.record_from_srgb(i, np.asarray(Image.open(coco / i).convert("RGB")), 0)

    return run_dir, load, sensitivity.dinov2_encoder(model, "patch")


def test_diagnose_script_runs_on_notebook01_dry_run(dry_run):
    import diagnose_compander as dc

    run_dir, load, encoder = dry_run
    with pytest.raises(ValueError, match="k_main"):
        dc.load_proposed(run_dir, 4)
    summary = dc.run(run_dir, load, encoder, torch.device("cpu"), [4, 5, 6], 2)
    assert summary["n_images"] == 3 and set(summary["mean_feature_mse"]) == {"4", "5", "6"}
    assert json.loads((run_dir / "diagnostics.json").read_text()) == json.loads(json.dumps(summary))
    assert len(list((run_dir / "diagnostics").glob("*.json"))) == 3
    # Without floored bins, passthrough must equal the plain proposed curve.
    if not any(summary["floored_bins"].values()):
        for b in ("4", "5", "6"):
            m = summary["mean_feature_mse"][b]
            assert m["proposed_passthrough"] == pytest.approx(m["proposed"], rel=1e-5)


def test_octave_regions_and_region_lut():
    assert octave_regions(64) == [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64)]
    assert octave_regions(16)[-1] == (8, 16)
    with pytest.raises(ValueError):
        octave_regions(12)
    level = 63
    lut = code_lut(proposed_curve(np.ones(8), np.arange(1.0, 9.0)), 3, level)
    out = region_lut(lut, level, 8, 2, 4)
    codes = np.arange(level + 1)
    inside = (codes * 8 // level >= 2) & (codes * 8 // level < 4)
    np.testing.assert_array_equal(out[inside], lut[inside])
    np.testing.assert_allclose(out[~inside], codes[~inside] / level, rtol=1e-6)


def test_torch_curve_matches_numpy_curve():
    curve = proposed_curve(np.array([5.0, 1.0, 0.5, 2.0, 0.1, 0.0, 1.0, 3.0]), np.ones(8))
    x = np.concatenate([np.linspace(0, 1, 1001), [0.125, 0.5, 1.0]])
    knots = torch.as_tensor(curve.y)
    np.testing.assert_allclose(curve_torch(torch.as_tensor(x), knots).numpy(), curve(x), atol=1e-12)
    v = curve(x)
    np.testing.assert_allclose(curve_inverse_torch(torch.as_tensor(v), knots).numpy(), curve.inverse(v), atol=1e-9)


def test_subtractive_dither_error_is_uniform_and_independent():
    from src.compander.curves import linear_curve

    x = torch.full((300, 300), 0.3, dtype=torch.float64)
    gen = torch.Generator().manual_seed(0)
    err = subtractive_dither(x, linear_curve(8), 3, gen) - x
    step = 1 / 7
    assert abs(err.mean().item()) < 3e-3
    assert err.var().item() == pytest.approx(step**2 / 12, rel=0.05)
    assert err.abs().max().item() <= step / 2 + 1e-12
    a, b = err[:, :-1].flatten(), err[:, 1:].flatten()
    assert abs(torch.corrcoef(torch.stack([a, b]))[0, 1].item()) < 0.03
    again = subtractive_dither(x, linear_curve(8), 3, torch.Generator().manual_seed(0)) - x
    assert torch.equal(err, again)


def test_subtractive_dither_survives_floored_bins_in_float32():
    """Regression: ~1e-10-wide floored segments collapsed to zero width in float32 -> NaN."""
    s = np.concatenate([np.ones(27), np.zeros(37)])
    curve = proposed_curve(s, np.ones(64))
    x = torch.linspace(0, 1, 100_001, dtype=torch.float32)
    out = subtractive_dither(x, curve, 6, torch.Generator().manual_seed(0))
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    low = x < 27 / 64 - 0.02
    assert (out[low] - x[low]).abs().max().item() <= (27 / 64) / 63 / 2 * 1.01  # half a step in the live bins


def test_summarize_attribution():
    regions = [(0, 1), (1, 2)]
    per_image = {i: {"region0:proposed@B4": [1.0, 0], "region1:proposed@B4": [2.0, 0],
                     "region0:proposed@B6": [0.3, 0], "region1:proposed@B6": [0.6, 0],
                     "dither:proposed@B4": [1.6, 0], "dither:proposed@B6": [0.1, 0],
                     "dither:log@B4": [3.2, 0], "dither:log@B6": [0.2, 0]} for i in ("a", "b")}
    test_results = {i: {"proposed@B4": [4.0, 0], "proposed@B6": [1.0, 0], "log@B4": [4.0, 0], "log@B6": [0.5, 0]} for i in ("a", "b")}
    predicted = {"region0:proposed@B4": 0.5, "region1:proposed@B4": 0.0, "region0:proposed@B6": 0.1,
                 "region1:proposed@B6": 0.2, "proposed@B4": 1.0, "proposed@B6": 0.0625,
                 "log@B4": 2.0, "log@B6": 0.125}
    s = summarize_attribution(per_image, test_results, predicted, regions, ["proposed"], ["proposed", "log"], [4, 6], 100)
    rows = s["attribution"]["proposed"]["4"]["regions"]
    assert rows[0]["measured_over_predicted"] == 2.0 and rows[1]["measured_over_predicted"] is None
    assert s["attribution"]["proposed"]["4"]["sum_of_regions_over_full"] == pytest.approx(0.75)
    assert s["attribution"]["proposed"]["6"]["sum_of_regions_over_full"] == pytest.approx(0.9)
    assert s["dither"]["proposed"]["per_bit_factor"] == {"dithered": pytest.approx(4.0), "undithered": pytest.approx(2.0), "theory": 4.0}
    g6 = s["gain_proposed_vs"]["6"]["log"]
    assert g6["dithered"]["point"] == pytest.approx(0.5) and g6["undithered"]["point"] == pytest.approx(-1.0)
    assert g6["predicted"] == pytest.approx(0.5)


def test_attribute_script_runs_on_notebook01_dry_run(dry_run):
    import attribute_compander as ac

    run_dir, load, encoder = dry_run
    summary = ac.run(run_dir, load, encoder, torch.device("cpu"), [4, 6], 2, n_resamples=50)
    assert summary["n_images"] == 3
    assert set(summary["attribution"]) == {"proposed", "log"} and set(summary["dither"]) == {"proposed", "log", "gamma"}
    assert len(summary["attribution"]["log"]["6"]["regions"]) == 5  # n_bins = 16
    assert set(summary["gain_proposed_vs"]["4"]) == {"log", "gamma"}
    assert len(list((run_dir / "attribution").glob("*.json"))) == 3
    before = {q.name: q.read_text() for q in (run_dir / "attribution").glob("*.json")}
    ac.run(run_dir, load, encoder, torch.device("cpu"), [4, 6], 2, n_resamples=50)  # resumes from cache
    assert {q.name: q.read_text() for q in (run_dir / "attribution").glob("*.json")} == before

    # A NaN entry (and anything matching the prefix) is recomputed; the rest is kept.
    path = sorted((run_dir / "attribution").glob("*.json"))[0]
    data = json.loads(path.read_text())
    good = data["dither:proposed@B4"]
    data["dither:proposed@B4"] = [float("nan"), float("nan")]
    data["region0:log@B4"] = [123.0, 0.0]
    path.write_text(json.dumps(data))
    ac.run(run_dir, load, encoder, torch.device("cpu"), [4, 6], 2, n_resamples=50, recompute_prefix="dither:")
    data = json.loads(path.read_text())
    assert data["dither:proposed@B4"] == pytest.approx(good) and data["region0:log@B4"] == [123.0, 0.0]
    assert ac.stale_conditions({"a": [1.0, 0.0], "dither:x": [1.0, 0.0]}, ["a", "b", "dither:x"], "dither:") == ["b", "dither:x"]


def test_eval_reconstructions_raises_on_non_finite():
    from src.compander.pipeline import eval_reconstructions
    from src.compander.records import record_from_srgb
    from tests.test_notebook01_dry_run import FakeDino

    rec = record_from_srgb("x", np.random.default_rng(0).integers(0, 256, (48, 64, 3), dtype=np.uint8), 0)
    enc = FakeDino().eval().forward_features
    with pytest.raises(FloatingPointError, match="bad"):
        eval_reconstructions(rec, {"ok": lambda c: c.float() / 4095, "bad": lambda c: c.float() * float("nan")},
                             lambda im: enc(im)["x_norm_patchtokens"], torch.device("cpu"))
