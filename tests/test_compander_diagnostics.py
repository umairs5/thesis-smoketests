import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.compander.curves import SLOPE_EPS, proposed_curve
from src.compander.diagnostics import (
    floored_bins,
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


def test_diagnose_script_runs_on_notebook01_dry_run(tmp_path, monkeypatch):
    import build_notebooks as bn
    import diagnose_compander as dc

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

    with pytest.raises(ValueError, match="k_main"):
        dc.load_proposed(run_dir, 4)
    encoder = sensitivity.dinov2_encoder(model, "patch")

    def load(i: str):
        return records.record_from_srgb(i, np.asarray(Image.open(coco / i).convert("RGB")), 0)

    summary = dc.run(run_dir, load, encoder, torch.device("cpu"), [4, 5, 6], 2)
    assert summary["n_images"] == 3 and set(summary["mean_feature_mse"]) == {"4", "5", "6"}
    assert json.loads((run_dir / "diagnostics.json").read_text()) == json.loads(json.dumps(summary))
    assert len(list((run_dir / "diagnostics").glob("*.json"))) == 3
    # Without floored bins, passthrough must equal the plain proposed curve.
    if not any(summary["floored_bins"].values()):
        for b in ("4", "5", "6"):
            m = summary["mean_feature_mse"][b]
            assert m["proposed_passthrough"] == pytest.approx(m["proposed"], rel=1e-5)
