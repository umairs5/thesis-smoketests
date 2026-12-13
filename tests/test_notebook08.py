"""Notebook 08: metrics, verdict rule, reuse of notebook 04/05 predictions, and a CPU dry run."""

import json
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import build_notebooks as bn  # noqa: E402

from src.common.io import JsonlStore, save_json  # noqa: E402
from tests.test_lcpf_instrument import mixed_items, runs_from  # noqa: E402
from tests.test_notebook05_dry_run import config05, fakes, run_notebook  # noqa: E402,F401

CANDS = ["G_grid", "G_esa", "H_lcpf"]


def nb08_metrics(preds: dict) -> dict:
    from src.lcpf.instrument import tangent_metrics

    its = mixed_items()
    m = tangent_metrics(its, runs_from(preds, its), "A", "B", "F", CANDS, n_resamples=100)
    drop = m["rectification_drop_slice"]
    m.update(fisheye_condition="B", rectified_condition="F",
             edge_slice={"name": "rectification_drop", "n": drop["n"], "accuracy": {c: a["point"] for c, a in drop["accuracy"].items()}})
    return m


def test_tangent_metrics_and_verdict():
    from src.lcpf.criteria import decide_tangent

    truth = [it.answer_index for it in mixed_items()]
    wrong = [1 - t for t in truth]
    preds = {
        "A": truth,                               # 100%
        "B": wrong[:10] + truth[10:],             # 50%
        "F": truth[:4] + wrong[4:8] + truth[8:],  # 80%; drops items 4..7 that A gets right
        "G_grid": wrong[:2] + truth[2:4] + truth[4:8] + wrong[8:10] + truth[10:],  # 80%, fixes F's drops
        "G_esa": wrong[:10] + truth[10:],         # 50%
        "H_lcpf": wrong[:12] + truth[12:],        # 40%
    }
    m = nb08_metrics(preds)
    assert m["best_candidate"] == "G_grid" and m["rectification_drop_slice"]["n"] == 4
    assert m["edge_slice"]["accuracy"]["G_grid"] == 1.0 and m["edge_slice"]["accuracy"]["F"] == 0.0
    assert m["vs_rectified"]["G_grid"]["accuracy_diff"]["point"] == pytest.approx(0.0)
    assert m["vs_fisheye"]["G_grid"]["accuracy_diff"]["point"] == pytest.approx(0.3)
    assert set(m["accuracy"]["G_esa"]) == {"all", "cvbench_relation", "whatsup"}
    verdict, reason = decide_tangent(m)
    assert verdict == "GO", reason

    preds["G_grid"] = wrong[:4] + truth[4:8] + wrong[8:10] + truth[10:]  # 70%: 10 pp below F -> BORDERLINE
    assert decide_tangent(nb08_metrics(preds))[0] == "BORDERLINE"
    preds["G_grid"] = wrong[:9] + truth[9:]  # 55%: only +5 pp... exactly 5 pp over B is not NO-GO
    assert decide_tangent(nb08_metrics(preds))[0] == "BORDERLINE"
    preds["G_grid"] = wrong[:10] + truth[10:]  # +0 pp over B -> NO-GO
    verdict, reason = decide_tangent(nb08_metrics(preds))
    assert verdict == "NO-GO" and "5 pp" in reason


def test_reference_env_and_subdir(tmp_path):
    from src.lcpf.runs import load_reference_predictions, reference_env_matches

    instrument = {"model": "m", "min_pixels": 1, "max_pixels": 2, "decoding": "g", "fisheye": {"framing": "contain"}}
    save_json(tmp_path / "summary.json", {"env": {"gpu": "Tesla T4", "dtype": "float16"},
                                          "metrics": {**instrument, "conditions": {"F": {"pixels": "rectified"}}}})
    save_json(tmp_path / "items.json", ["a"])
    JsonlStore(tmp_path / "test" / "preds_F.jsonl").add({"item_id": "a", "pred": 0, "correct": True})
    assert reference_env_matches(tmp_path, "Tesla T4", "float16") and not reference_env_matches(tmp_path, "NVIDIA L4", "bfloat16")
    out = load_reference_predictions(tmp_path, ["F"], ["a"], {"F": {"pixels": "rectified"}}, instrument, "Tesla T4", "float16", "test")
    assert out["F"]["a"]["correct"] is True


def config08(**overrides) -> dict:
    spec = next(s for s in bn.SPECS if s.filename.startswith("08_"))
    return {**spec.exp_config, "n_cvbench": 2, "n_whatsup": 4, "max_new_tokens": 3, "n_bootstrap": 100, **overrides}


def test_notebook08_dry_run_recomputes_references_and_resumes(fakes):  # noqa: F811
    run_dir = fakes / "run08"
    summary = run_notebook("08_", config08(reference=None), run_dir)
    m = summary["metrics"]
    assert summary["verdict"] in ("GO", "BORDERLINE", "NO-GO")
    assert m["n_items"] == 6 and m["candidates"] == CANDS
    assert m["reference_used"] == {"A_clean": None, "B_fisheye": None, "rect_75": None}
    assert (run_dir / "nb08_samples.png").exists()
    assert set(m["vs_rectified"]) == {"B_fisheye", *CANDS} and set(m["vs_fisheye"]) == {"rect_75", *CANDS}
    assert m["edge_slice"]["n"] == m["rectification_drop_slice"]["n"]
    assert len(list(run_dir.glob("preds_*.jsonl"))) == 6
    before = {p.name: p.read_text() for p in run_dir.glob("preds_*.jsonl")}
    (run_dir / "summary.json").unlink()
    again = run_notebook("08_", config08(reference=None), run_dir)
    assert {p.name: p.read_text() for p in run_dir.glob("preds_*.jsonl")} == before
    assert again["metrics"]["vs_rectified"] == m["vs_rectified"]


def test_notebook08_reuses_notebook04_and_05_when_the_gpu_matches(fakes):  # noqa: F811
    spec04 = next(s for s in bn.SPECS if s.filename.startswith("04_"))
    run04, run05 = fakes / "run04", fakes / "run05"
    run_notebook("04_", {**spec04.exp_config, "n_cvbench": 2, "n_whatsup": 4, "max_new_tokens": 3, "n_bootstrap": 100}, run04)
    run_notebook("05_", config05(n_cvbench=2, n_whatsup=4, rect_grid_deg=[75.0], reference_run=str(run04)), run05)
    ref = {"A_clean": {"run": str(run04), "subdir": ""}, "B_fisheye": {"run": str(run04), "subdir": ""},
           "rect_75": {"run": str(run05), "subdir": "test"}}
    m = run_notebook("08_", config08(reference=ref), fakes / "run08")["metrics"]
    assert m["reference_used"] == {"A_clean": str(run04), "B_fisheye": str(run04), "rect_75": str(run05)}
    assert not (fakes / "run08" / "preds_B_fisheye.jsonl").exists()
    acc04 = json.loads((run04 / "summary.json").read_text())["metrics"]["accuracy"]
    assert m["accuracy"]["B_fisheye"]["all"] == acc04["B_fisheye"]["all"]
