import json
import random
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import numpy as np
import pytest

from src.common.env import package_versions
from src.common.gpu import dtype_for_gpu
from src.common.seeding import seed_python_numpy
from src.common.summary import build_summary, extract_summary, finalize_run

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["NVIDIA L4", "NVIDIA A100-SXM4-40GB", "NVIDIA H100 80GB HBM3"])
def test_bf16_gpus(name):
    assert dtype_for_gpu(name) == ("bfloat16", None)


def test_t4_uses_fp16_with_warning():
    dtype, warning = dtype_for_gpu("Tesla T4")
    assert dtype == "float16" and warning and "WARNING" in warning


def test_unknown_gpu_raises():
    with pytest.raises(RuntimeError):
        dtype_for_gpu("Tesla V100-SXM2-16GB")


def test_seeding_is_reproducible():
    seed_python_numpy(123)
    first = (random.random(), np.random.rand())
    seed_python_numpy(123)
    assert (random.random(), np.random.rand()) == first


def test_missing_package_raises():
    with pytest.raises(PackageNotFoundError):
        package_versions(["definitely-not-a-real-package-xyz"])


def test_summary_roundtrip_through_notebook_outputs(tmp_path):
    s = build_summary("exp", str(tmp_path), {"mse": 0.1}, "GO", "reason", {"gpu": "L4"})
    line = finalize_run(tmp_path, s)
    assert "\n" not in line and line.startswith('{"THESIS_SUMMARY"')
    assert (tmp_path / "summary.json").exists()
    nb = {"cells": [
        {"outputs": [{"output_type": "stream", "text": ["noise\n", "{not json\n"]}]},
        {"outputs": [{"output_type": "stream", "text": "Resuming\n" + line + "\n"}]},
    ]}
    assert extract_summary(nb) == s


def test_summary_rejects_bad_verdict(tmp_path):
    with pytest.raises(ValueError):
        build_summary("exp", "d", {}, "MAYBE", "", {})  # type: ignore[arg-type]


def test_extract_summary_raises_when_absent():
    with pytest.raises(ValueError):
        extract_summary({"cells": [{"outputs": []}]})


def test_generated_notebooks_are_valid_and_in_sync():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import build_notebooks as bn

    for spec in bn.SPECS:
        nb = bn.build_notebook(spec)
        setup = "".join(nb["cells"][1]["source"])
        compile(setup, spec.filename, "exec")  # syntax check without running Colab code
        assert f'EXP = "{spec.exp}"' in setup
        assert "ghp_" not in setup and "github_pat_" not in setup
        on_disk = REPO_ROOT / "notebooks" / spec.filename
        assert json.loads(on_disk.read_text(encoding="utf-8"))["cells"][1]["source"] == nb["cells"][1]["source"], (
            f"{spec.filename} cell 1 differs from the template; run scripts/build_notebooks.py --force"
        )
