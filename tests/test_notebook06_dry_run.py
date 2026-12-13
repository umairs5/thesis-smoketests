"""Execute notebook 06 (LoRA probe) on CPU with fresh tiny real-class Qwen2.5-VL models per arm."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("peft")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import build_notebooks as bn  # noqa: E402

from tests.qwen_tiny import FakeTrainProcessor, tiny_model  # noqa: E402
from tests.test_notebook03_dry_run import fake_whatsup  # noqa: E402
from tests.test_notebook04_dry_run import fake_cvbench  # noqa: E402


def fake_captions(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "captions_train2017.json"
    path.write_text(json.dumps({"annotations": [{"image_id": i, "caption": f"a thing {i}"} for i in range(20)]}))
    return path


def fake_train_images(root: Path, image_ids, workers=16) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for i in image_ids:
        Image.fromarray(np.random.default_rng(i).integers(0, 256, (40, 60, 3), dtype=np.uint8)).save(root / f"{i:012d}.jpg")


def test_notebook06_runs_end_to_end_and_resumes(tmp_path, monkeypatch):
    import src.common.paths as paths
    import src.lcpf.data as data
    import src.lcpf.qwen as qwen

    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(data, "fetch_whatsup", fake_whatsup)
    monkeypatch.setattr(data, "load_cvbench_items", fake_cvbench)
    monkeypatch.setattr(data, "fetch_coco_train_captions", fake_captions)
    monkeypatch.setattr(data, "fetch_coco_train_images", fake_train_images)
    loads = []

    def load(*a, **k):
        loads.append(1)
        return tiny_model(), FakeTrainProcessor()  # a fresh base model per arm, as from disk

    monkeypatch.setattr(qwen, "load_qwen", load)
    spec = next(s for s in bn.SPECS if s.filename.startswith("06_"))
    train = {**spec.exp_config["train"], "n_samples": 4, "grad_accum": 2, "checkpoint_every": 2, "rank": 4, "alpha": 8}
    config = {**spec.exp_config, "lcpf_k": 1.1, "n_cvbench": 4, "n_whatsup": 4, "train": train, "max_new_tokens": 3, "n_bootstrap": 100}
    run_dir = tmp_path / "run"

    def run(env: dict, cfg: dict = config) -> dict:
        ns = {"EXP": spec.exp, "EXP_CONFIG": cfg, "SEED": 0, "RUN_DIR": run_dir, "METRICS": {}, "ENV": env, "DTYPE": torch.float32}
        for cell in bn.build_notebook(spec)["cells"][2:]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"]).replace('torch.device("cuda")', 'torch.device("cpu")')
                exec(compile(src, spec.filename, "exec"), ns)
        return json.loads((run_dir / "summary.json").read_text())

    env = {"gpu": "cpu-test", "dtype": "bfloat16"}
    with pytest.raises(RuntimeError, match="bfloat16"):
        run({"gpu": "Tesla T4", "dtype": "float16"})
    with pytest.raises(ValueError, match="lcpf_k"):
        run(env, {**config, "lcpf_k": None})

    summary = run(env)
    m = summary["metrics"]
    assert summary["verdict"] in ("GO", "BORDERLINE", "NO-GO") and len(loads) == 3
    assert set(m["accuracy"]) == {f"{ph}:{a}" for ph in ("zeroshot", "adapted") for a in ("default", "fishrope", "lcpf")}
    assert m["arms"]["fishrope"]["fishrope"] and m["arms"]["lcpf"]["k"] == 1.1
    assert all(m["train_loss"][a]["steps"] == 2 for a in ("default", "fishrope", "lcpf"))
    # Benchmark COCO image 3 is in the (fake) train captions and must be excluded from training.
    assert m["train_overlap_check"] == {"benchmark_coco_images": 1, "benchmark_coco_by_split": {"train": 0, "val": 1},
                                        "benchmark_ids_in_train2017_captions": 1}
    assert 3 not in [i for i, _ in json.loads((run_dir / "train_samples.json").read_text())]
    assert set(m["format_drift_adapted_minus_zeroshot"]["lcpf"]) == {"unparsable_rate", "strict_format_rate", "mean_answer_chars"}
    assert m["answer_format"]["adapted:lcpf"]["all"]["n"] == 8
    for arm in ("default", "fishrope", "lcpf"):
        assert (run_dir / arm / "adapter_final.pt").exists()
        assert len((run_dir / arm / "preds_adapted.jsonl").read_text().splitlines()) == 8

    # Resume: finished arms load no model and regenerate nothing.
    before = {p: p.read_text() for p in run_dir.rglob("preds_*.jsonl")}
    (run_dir / "summary.json").unlink()
    again = run(env)
    assert len(loads) == 3 and {p: p.read_text() for p in run_dir.rglob("preds_*.jsonl")} == before
    assert again["metrics"]["comparisons"] == m["comparisons"]
