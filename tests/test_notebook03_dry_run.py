"""Execute notebook 03's stage cells + final cell on CPU with a tiny real-class Qwen2.5-VL."""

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


def fake_whatsup(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    entries = {"controlled_a.json": [], "controlled_b.json": []}
    for name, folder in (("controlled_a.json", "controlled_images"), ("controlled_b.json", "controlled_clevr")):
        for k in range(6):
            side = "left" if k % 2 == 0 else "right"
            rel = f"data/{folder}/mug_{side}_of_knife{k}.jpeg"
            img = root / rel.removeprefix("data/")
            img.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)).save(img)
            other = "right" if side == "left" else "left"
            entries[name].append({"image_path": rel, "caption_options": [
                f"A mug to the {side} of a knife", "A mug on a knife", "A mug under a knife", f"A mug to the {other} of a knife"]})
    for name, data in entries.items():
        (root / name).write_text(json.dumps(data))
    (root / "coco_qa_two_obj.json").write_text(json.dumps([]))


def test_notebook03_runs_end_to_end_and_resumes(tmp_path, monkeypatch):
    import src.common.paths as paths
    import src.lcpf.data as data
    import src.lcpf.qwen as qwen

    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(data, "fetch_whatsup", fake_whatsup)
    model = tiny_model()
    monkeypatch.setattr(qwen, "load_qwen", lambda *a, **k: (model, FakeProcessor()))

    spec = next(s for s in bn.SPECS if s.filename.startswith("03_"))
    config = {**spec.exp_config, "n_items": 8, "identity_images": 2, "max_new_tokens": 3, "n_bootstrap": 100}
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
    assert summary["verdict"] in ("GO", "NO-GO")
    assert all(d["hooked_vs_stock"] == 0.0 for d in m["identity_check"])
    assert set(m["accuracy"]) == {"default", "mirror_w_vit", "mirror_w_llm"}
    assert m["n_items"] == 8 and m["accuracy"]["default"]["n"] == 8
    assert 0.0 <= m["vs_default"]["mirror_w_vit"]["answer_changed_rate"] <= 1.0
    lines = (run_dir / "preds_mirror_w_vit.jsonl").read_text().splitlines()
    assert len(lines) == 8 and {"raw", "pred", "correct"} <= set(json.loads(lines[0]))

    # Resume: predictions are not regenerated.
    before = {p.name: p.read_text() for p in run_dir.glob("preds_*.jsonl")}
    (run_dir / "summary.json").unlink()
    again = run()
    assert {p.name: p.read_text() for p in run_dir.glob("preds_*.jsonl")} == before
    assert again["metrics"]["vs_default"] == m["vs_default"]


def test_notebook03_identity_check_stops_on_non_finite_logits(tmp_path, monkeypatch):
    """fp16 overflow gives NaN logits; NaN > NaN is False, so the diff check alone would pass silently."""
    import src.common.paths as paths
    import src.lcpf.data as data
    import src.lcpf.qwen as qwen

    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(data, "fetch_whatsup", fake_whatsup)
    model = tiny_model()
    monkeypatch.setattr(qwen, "load_qwen", lambda *a, **k: (model, FakeProcessor()))
    monkeypatch.setattr(qwen, "prefill_logits", lambda m, inputs: torch.full((1, 3, 5), float("nan")))
    spec = next(s for s in bn.SPECS if s.filename.startswith("03_"))
    ns = {"EXP": spec.exp, "EXP_CONFIG": {**spec.exp_config, "n_items": 8, "identity_images": 1}, "SEED": 0,
          "RUN_DIR": tmp_path / "run", "METRICS": {}, "ENV": {"gpu": "cpu-test"}, "DTYPE": torch.float16}
    with pytest.raises(FloatingPointError, match="non-finite stock logits"):
        for cell in bn.build_notebook(spec)["cells"][2:]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"]).replace('torch.device("cuda")', 'torch.device("cpu")')
                exec(compile(src, spec.filename, "exec"), ns)
