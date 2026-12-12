"""Execute notebook 01's stage cells + final cell on CPU with tiny data and a stand-in encoder.

Catches wiring bugs (names, keys, caching, resume) before spending Colab GPU time.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import build_notebooks as bn  # noqa: E402


class FakeDino(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.patch = nn.Conv2d(3, 8, kernel_size=14, stride=14)
        self.norm = nn.LayerNorm(8)

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        t = self.norm(self.patch(x).flatten(2).transpose(1, 2))
        return {"x_norm_patchtokens": t, "x_norm_clstoken": t.mean(1)}


def run_cells(spec, namespace: dict) -> None:
    nb = bn.build_notebook(spec)
    for cell in nb["cells"][2:]:  # skip title + Colab setup cell
        if cell["cell_type"] == "code":
            src = "".join(cell["source"]).replace('torch.device("cuda")', 'torch.device("cpu")')
            exec(compile(src, spec.filename, "exec"), namespace)


def test_notebook01_runs_end_to_end_and_resumes(tmp_path, monkeypatch):
    import src.compander.records as records
    import src.compander.sensitivity as sensitivity

    coco = tmp_path / "coco" / "val2017"
    coco.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(8):
        Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(coco / f"{i:012d}.jpg")
    monkeypatch.setattr(records, "fetch_coco_val2017", lambda zip_dir, extract_dir: coco)
    model = FakeDino().eval().requires_grad_(False)
    monkeypatch.setattr(sensitivity, "load_dinov2", lambda device, name=None: model)

    spec = next(s for s in bn.SPECS if s.filename.startswith("01_"))
    config = {
        **spec.exp_config, "data_source": "synthetic_coco", "n_calibration": 3, "n_test": 3,
        "n_bins": 16, "probe_checkpoints": [2, 4], "k_main": 2, "n_bootstrap": 100,
    }
    run_dir = tmp_path / "run"

    def fresh_namespace() -> dict:
        return {"EXP": spec.exp, "EXP_CONFIG": config, "SEED": 0, "RUN_DIR": run_dir, "METRICS": {}, "ENV": {"gpu": "cpu-test"}}

    ns = fresh_namespace()
    try:
        run_cells(spec, ns)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True

    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["verdict"] in ("GO", "BORDERLINE", "NO-GO")
    m = summary["metrics"]
    assert m["data_source"] == "synthetic_coco" and m["n_test"] == 3
    assert set(m["feature_mse"]) == {"linear", "log", "gamma", "density_only", "proposed"}
    assert set(m["selected_on_calibration"]) == {"3", "4", "5", "6"}
    assert "log2_slope_proposed" in m["theory"] and "K2" in m["k_ablation_curve_l1_vs_K4"]
    assert (run_dir / "plots" / "calibration.png").exists()
    for stage in ("data", "sensitivity", "curves", "select_baselines", "test_eval", "analysis"):
        assert stage in m["elapsed_s"]

    # Resume: a second session reuses every cached per-image result (no recomputation).
    cached = {p: p.stat().st_mtime_ns for p in run_dir.rglob("*") if p.suffix in (".npz", ".json") and p.parent.name in ("calib", "select", "test")}
    assert len(cached) == 9
    (run_dir / "summary.json").unlink()
    run_cells(spec, fresh_namespace())
    assert all(p.stat().st_mtime_ns == t for p, t in cached.items())
    assert json.loads((run_dir / "summary.json").read_text())["metrics"]["feature_mse"] == m["feature_mse"]
