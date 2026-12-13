"""Execute notebook 04's stage cells + final cell on CPU with a tiny real-class Qwen2.5-VL."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("transformers")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import build_notebooks as bn  # noqa: E402

from tests.qwen_tiny import FakeProcessor, tiny_model  # noqa: E402
from tests.test_notebook03_dry_run import fake_whatsup  # noqa: E402


class FakeCVBench:
    """Column access ds["idx"] and row access ds[n]["image"], like a datasets.Dataset."""

    def __init__(self, n: int) -> None:
        rng = np.random.default_rng(1)
        self.rows = [{"idx": 100 + i, "image": Image.fromarray(rng.integers(0, 256, (45, 70, 3), dtype=np.uint8))} for i in range(n)]

    def __getitem__(self, key):
        return [r[key] for r in self.rows] if isinstance(key, str) else self.rows[key]


def fake_cvbench():
    from src.lcpf.data import cvbench_item

    rows = [{"idx": 100 + i, "task": "Relation" if i % 2 else "Count", "question": "q?", "choices": ["left", "right"],
             "answer": "(A)", "source": "COCO" if i == 0 else "ADE20K", "bbox": None, "filename": f"f{i}.png",
             "source_filename": "/coco/val2017/000000000003.jpg" if i == 0 else None} for i in range(8)]
    return [cvbench_item(r) for r in rows], FakeCVBench(8)


def test_notebook04_runs_end_to_end_and_resumes(tmp_path, monkeypatch):
    import src.common.paths as paths
    import src.lcpf.data as data
    import src.lcpf.qwen as qwen

    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(data, "fetch_whatsup", fake_whatsup)
    monkeypatch.setattr(data, "load_cvbench_items", fake_cvbench)
    model = tiny_model()
    monkeypatch.setattr(qwen, "load_qwen", lambda *a, **k: (model, FakeProcessor()))

    spec = next(s for s in bn.SPECS if s.filename.startswith("04_"))
    config = {**spec.exp_config, "n_cvbench": 4, "n_whatsup": 4, "max_new_tokens": 3, "n_bootstrap": 100}
    run_dir = tmp_path / "run"

    def run() -> dict:
        ns = {"EXP": spec.exp, "EXP_CONFIG": config, "SEED": 0, "RUN_DIR": run_dir, "METRICS": {},
              "ENV": {"gpu": "cpu-test"}, "DTYPE": torch.float32}
        for cell in bn.build_notebook(spec)["cells"][2:]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"]).replace('torch.device("cuda")', 'torch.device("cpu")')
                exec(compile(src, spec.filename, "exec"), ns)
        return json.loads((run_dir / "summary.json").read_text())

    summary = run()
    m = summary["metrics"]
    assert summary["verdict"] in ("STRONG-GO", "GO", "BORDERLINE", "NO-GO")
    assert set(m["accuracy"]) == set(config["conditions"]) and m["n_items"] == 8
    assert m["n_by_group"] == {"cvbench_count": 2, "cvbench_relation": 2, "whatsup": 4}
    assert m["best_lcpf"] in ("C_lcpf_k1.1", "D_lcpf_k2", "E_lcpf_k2_vit") and m["fisheye"]["framing"] == "contain"
    assert m["n_items_with_boxes"] == 0 and "damage_split" in m
    assert len(list((run_dir / "examples").glob("*.png"))) == 3 * 3  # 3 groups x {clean, fisheye, rectified}
    lines = (run_dir / "preds_C_lcpf_k1.1.jsonl").read_text().splitlines()
    assert len(lines) == 8 and {"raw", "pred", "correct", "condition"} <= set(json.loads(lines[0]))

    # Resume: predictions are not regenerated.
    before = {p.name: p.read_text() for p in run_dir.glob("preds_*.jsonl")}
    (run_dir / "summary.json").unlink()
    again = run()
    assert {p.name: p.read_text() for p in run_dir.glob("preds_*.jsonl")} == before
    assert again["metrics"]["vs_fisheye"] == m["vs_fisheye"]


def test_lcpf_changes_tiny_model_logits_on_fisheye():
    """The LCPF condition must reach the model: logits differ from plain fisheye on the same pixels."""
    from src.lcpf.conditions import Condition, FisheyeSetup, condition_hooks, condition_image
    from src.lcpf.qwen import build_inputs, prefill_logits
    from src.lcpf.qwen_hooks import position_hooks

    model, proc = tiny_model(), FakeProcessor()
    setup = FisheyeSetup(80.0, "contain", 60.0)
    img = np.random.default_rng(0).integers(0, 256, (45, 70, 3), dtype=np.uint8)
    fish = condition_image(img, Condition("B", "fisheye"), setup)
    inputs = build_inputs(proc, Image.fromarray(fish), "q", torch.device("cpu"))
    plain = prefill_logits(model, inputs)
    with position_hooks(model, **condition_hooks(Condition("C", "fisheye", 1.1), (70, 45), setup)):
        lcpf = prefill_logits(model, inputs)
    assert not torch.equal(plain, lcpf) and torch.isfinite(lcpf).all()
