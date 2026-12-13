"""Execute notebook 05 on CPU with a tiny real-class Qwen2.5-VL, with and without reusing notebook 04's A/B."""

import json
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import build_notebooks as bn  # noqa: E402

from tests.qwen_tiny import FakeProcessor, tiny_model  # noqa: E402
from tests.test_notebook03_dry_run import fake_whatsup  # noqa: E402
from tests.test_notebook04_dry_run import fake_cvbench  # noqa: E402

ENV = {"gpu": "cpu-test", "dtype": "float32"}


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    import src.common.paths as paths
    import src.lcpf.data as data
    import src.lcpf.qwen as qwen

    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(data, "fetch_whatsup", fake_whatsup)
    monkeypatch.setattr(data, "load_cvbench_items", fake_cvbench)
    model = tiny_model()
    monkeypatch.setattr(qwen, "load_qwen", lambda *a, **k: (model, FakeProcessor()))
    return tmp_path


def run_notebook(prefix: str, config: dict, run_dir: Path) -> dict:
    spec = next(s for s in bn.SPECS if s.filename.startswith(prefix))
    ns = {"EXP": spec.exp, "EXP_CONFIG": config, "SEED": 0, "RUN_DIR": run_dir, "METRICS": {}, "ENV": dict(ENV),
          "DTYPE": torch.float32}
    for cell in bn.build_notebook(spec)["cells"][2:]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"]).replace('torch.device("cuda")', 'torch.device("cpu")')
            exec(compile(src, spec.filename, "exec"), ns)
    return json.loads((run_dir / "summary.json").read_text())


def config05(**overrides) -> dict:
    spec = next(s for s in bn.SPECS if s.filename.startswith("05_"))
    return {**spec.exp_config, "n_cvbench": 4, "n_whatsup": 4, "dev_per_group_max": 2, "k_grid": [2.0, 1.1, 1.0],
            "rect_grid_deg": [60.0, 75.0], "max_new_tokens": 3, "n_bootstrap": 100, **overrides}


def test_notebook05_recomputes_reference_and_resumes(fakes):
    run_dir = fakes / "run05"
    summary = run_notebook("05_", config05(reference_run=None), run_dir)
    m = summary["metrics"]
    assert summary["verdict"] in ("STRONG-GO", "GO", "BORDERLINE", "NO-GO")
    assert m["n_items"] == 8 and m["n_dev"] == 8 and m["dev_by_group"] == {"cvbench_count": 2, "cvbench_relation": 2, "whatsup": 4}
    assert set(json.loads((run_dir / "items.json").read_text())).isdisjoint(json.loads((run_dir / "dev_items.json").read_text()))
    sel = m["selected_on_dev"]
    assert sel["lcpf"] in ("lcpf_k2", "lcpf_k1.1", "lcpf_k1") and sel["rectified"] in ("rect_60", "rect_75")
    assert m["best_lcpf"] == sel["lcpf"] and m["lcpf_conditions"] == [sel["lcpf"]]
    assert set(m["dev"]["accuracy"]) == {"A_clean", "B_fisheye", "lcpf_k2", "lcpf_k1.1", "lcpf_k1", "rect_60", "rect_75"}
    assert set(m["accuracy"]) == {"A_clean", "B_fisheye", sel["lcpf"], sel["rectified"]}
    assert "mcnemar_p" in m["lcpf_vs_rectified"]
    assert len(list((run_dir / "dev").glob("preds_*.jsonl"))) == 7 and len(list((run_dir / "test").glob("preds_*.jsonl"))) == 4

    before = {p: p.read_text() for p in run_dir.rglob("preds_*.jsonl")}
    (run_dir / "summary.json").unlink()
    again = run_notebook("05_", config05(reference_run=None), run_dir)
    assert {p: p.read_text() for p in run_dir.rglob("preds_*.jsonl")} == before
    assert again["metrics"]["vs_fisheye"] == m["vs_fisheye"]


def test_notebook05_reuses_notebook04_predictions(fakes):
    spec04 = next(s for s in bn.SPECS if s.filename.startswith("04_"))
    ref = fakes / "run04"
    run_notebook("04_", {**spec04.exp_config, "n_cvbench": 4, "n_whatsup": 4, "max_new_tokens": 3, "n_bootstrap": 100}, ref)
    run_dir = fakes / "run05"
    summary = run_notebook("05_", config05(reference_run=str(ref)), run_dir)
    m = summary["metrics"]
    assert m["reference_run"] == str(ref)
    assert not (run_dir / "test" / "preds_A_clean.jsonl").exists()  # reused, not recomputed
    ref_acc = json.loads((ref / "summary.json").read_text())["metrics"]["accuracy"]
    assert m["accuracy"]["A_clean"]["all"] == ref_acc["A_clean"]["all"]
    assert m["accuracy"]["B_fisheye"]["all"] == ref_acc["B_fisheye"]["all"]

    # A different decoding setting must refuse the reuse.
    with pytest.raises(ValueError, match="cannot reuse"):
        run_notebook("05_", config05(reference_run=str(ref), max_new_tokens=4), fakes / "run05b")
