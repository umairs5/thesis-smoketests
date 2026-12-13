"""Generate the four Colab notebooks from one template so cell 1 stays identical.

Usage:  python scripts/build_notebooks.py [--force]

Existing notebooks are never overwritten without --force (they may hold edits or
saved outputs you want to keep).
"""

from __future__ import annotations

import argparse
import json
import pprint
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = REPO_ROOT / "notebooks"
CELLS_DIR = REPO_ROOT / "scripts" / "notebook_cells"  # <notebook stem>.py, cells split by "# %%"
GITHUB_OWNER = "umairs5"
REPO_NAME = "thesis-smoketests"


@dataclass(frozen=True)
class NotebookSpec:
    filename: str
    exp: str
    criteria: str  # "module:function" returning (verdict, reason) from METRICS
    title: str
    stages: tuple[str, ...]  # placeholder stage names, used only when no cells file exists
    exp_config: dict[str, Any] = field(default_factory=dict)

    @property
    def cells_file(self) -> Path:
        return CELLS_DIR / (Path(self.filename).stem + ".py")


SPECS = (
    NotebookSpec(
        "01_compander_feature_mse.ipynb",
        "compander_feature_mse",
        "src.compander.criteria:decide",
        "D1 compander: frozen DINOv2 feature MSE under low-bit RAW companding",
        (),
        {
            "data_source": "pascalraw",  # or "synthetic_coco" (record the switch; never automatic)
            "pascalraw_dir": "/content/drive/MyDrive/thesis_smoketests/data/pascalraw",
            "max_number": 1500,  # pool = images 2014_000001..1500 (bounds the archive stream)
            "n_calibration": 300,
            "n_test": 300,
            "bits": [3, 4, 5, 6],
            "n_bins": 64,
            "share_green": True,
            "centroid_decoder": False,
            "token": "patch",
            "probe_checkpoints": [4, 8, 16],
            "k_main": 8,
            "n_bootstrap": 10000,
        },
    ),
    NotebookSpec(
        "02_compander_detection.ipynb",
        "compander_detection",
        "src.compander.criteria:decide_detection",
        "D1 compander: downstream detection with a frozen DINOv2",
        ("Load RAW data and annotations", "Apply companders", "Detection evaluation + paired statistics"),
    ),
    NotebookSpec(
        "03_lcpf_instrument_check.ipynb",
        "lcpf_instrument_check",
        "src.lcpf.criteria:decide_instrument",
        "D2 LCPF: instrument check, are the position hooks live in frozen Qwen2.5-VL-3B?",
        (),
        {
            "model": "Qwen/Qwen2.5-VL-3B-Instruct",
            "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3",
            "min_pixels": 256 * 28 * 28,
            "max_pixels": 1280 * 28 * 28,
            "n_items": 200,  # What'sUp left/right, clean images, balanced left vs right
            "identity_images": 3,
            "max_new_tokens": 8,
            "n_bootstrap": 10000,
        },
    ),
    NotebookSpec(
        "04_lcpf_main.ipynb",
        "lcpf_main",
        "src.lcpf.criteria:decide_main",
        "D2 LCPF: main test, fisheye accuracy with and without lens-consistent positions",
        (),
        {
            "model": "Qwen/Qwen2.5-VL-3B-Instruct",
            "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3",
            "min_pixels": 256 * 28 * 28,
            "max_pixels": 1280 * 28 * 28,
            "n_cvbench": 600,  # 300 Relation + 300 Count
            "n_whatsup": 600,  # 300 left + 300 right
            "theta_max_deg": 80.0,
            "framing": "contain",  # chosen 2026-12-13: whole source visible, black corners
            "rectified_theta_limit_deg": 60.0,
            "conditions": {
                "A_clean": {"pixels": "clean"},
                "B_fisheye": {"pixels": "fisheye"},
                "C_lcpf_k1.1": {"pixels": "fisheye", "k": 1.1, "target": "both"},
                "D_lcpf_k2": {"pixels": "fisheye", "k": 2.0, "target": "both"},
                "E_lcpf_k2_vit": {"pixels": "fisheye", "k": 2.0, "target": "vit"},
                "F_rectified": {"pixels": "rectified"},
            },
            "max_new_tokens": 8,
            "n_bootstrap": 10000,
        },
    ),
    NotebookSpec(
        "05_lcpf_k_sweep.ipynb",
        "lcpf_k_sweep",
        "src.lcpf.criteria:decide_main",
        "D2 LCPF: choose k and the rectified view on a dev split, confirm on notebook 04's test items",
        (),
        {
            "model": "Qwen/Qwen2.5-VL-3B-Instruct",
            "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3",
            "min_pixels": 256 * 28 * 28,
            "max_pixels": 1280 * 28 * 28,
            "n_cvbench": 600,  # test split = notebook 04's
            "n_whatsup": 600,
            "dev_per_group_max": 150,  # dev: up to 150 per CV-Bench task and per What'sUp side, disjoint from test
            "theta_max_deg": 80.0,
            "framing": "contain",
            "rectified_theta_limit_deg": 60.0,  # notebook 04's F (kept for the reuse check)
            "reference_conditions": {"A_clean": {"pixels": "clean"}, "B_fisheye": {"pixels": "fisheye"}},
            "k_grid": [1.5, 1.3, 1.2, 1.1, 1.05, 1.0],  # milder first: dev ties go to the larger k
            "rect_grid_deg": [60.0, 70.0, 75.0],
            "lcpf_target": "both",
            "reference_run": "/content/drive/MyDrive/thesis_smoketests/lcpf_main/20261213T153137Z",  # None: recompute A, B
            "max_new_tokens": 8,
            "n_bootstrap": 10000,
        },
    ),
    NotebookSpec(
        "06_lcpf_lora_probe.ipynb",
        "lcpf_lora_probe",
        "src.lcpf.criteria:decide_lora",
        "D2 LCPF: LoRA probe, default vs FishRoPE vs LCPF positions after light adaptation",
        (),
        {
            "model": "Qwen/Qwen2.5-VL-3B-Instruct",
            "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3",
            "min_pixels": 256 * 28 * 28,
            "max_pixels": 1280 * 28 * 28,
            "n_cvbench": 600,  # test split = notebook 04's
            "n_whatsup": 600,
            "theta_max_deg": 80.0,
            "framing": "contain",
            "rectified_theta_limit_deg": 60.0,  # unused here (no rectified arm)
            "lcpf_k": 1.5,  # notebook 05 dev selection (2026-12-13): k=1.5 tied k=1.3 at 62.5%; tie -> milder k
            "lcpf_target": "both",
            "train": {
                "n_samples": 5000,
                "prompt": "Describe this image in one sentence.",
                "rank": 16,
                "alpha": 32,
                "dropout": 0.05,
                "lr": 2e-4,
                "warmup_frac": 0.05,
                "grad_accum": 8,
                "max_grad_norm": 1.0,
                "checkpoint_every": 1000,
            },
            "max_new_tokens": 8,
            "n_bootstrap": 10000,
        },
    ),
    NotebookSpec(
        "08_tangent_patch_smoketest.ipynb",
        "tangent_patch_smoketest",
        "src.lcpf.criteria:decide_tangent",
        "D2 follow-up: lens-aware tangent-plane patch sampling (locally rectified 28 x 28 tokens)",
        (),
        {
            "model": "Qwen/Qwen2.5-VL-3B-Instruct",
            "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3",
            "min_pixels": 256 * 28 * 28,
            "max_pixels": 1280 * 28 * 28,
            "n_cvbench": 600,  # test split = notebooks 04/05
            "n_whatsup": 600,
            "theta_max_deg": 80.0,
            "framing": "contain",
            "rectified_theta_limit_deg": 60.0,  # notebook 04's default (kept for the reuse check); F is rect_75 below
            "conditions": {
                "A_clean": {"pixels": "clean"},
                "B_fisheye": {"pixels": "fisheye"},
                "rect_75": {"pixels": "rectified", "theta_limit_deg": 75.0},
                "G_grid": {"pixels": "tangent_grid"},
                "G_esa": {"pixels": "tangent_esa"},
                "H_lcpf": {"pixels": "tangent_grid", "k": 1.5, "target": "both"},  # notebook 05's dev-chosen k
            },
            "roles": {"clean": "A_clean", "fisheye": "B_fisheye", "rectified": "rect_75"},
            # Reused only when the session's GPU and dtype equal the reference run's; otherwise recomputed.
            "reference": {
                "A_clean": {"run": "/content/drive/MyDrive/thesis_smoketests/lcpf_main/20261213T153137Z", "subdir": ""},
                "B_fisheye": {"run": "/content/drive/MyDrive/thesis_smoketests/lcpf_main/20261213T153137Z", "subdir": ""},
                "rect_75": {"run": "/content/drive/MyDrive/thesis_smoketests/lcpf_k_sweep/20261213T175252Z", "subdir": "test"},
            },
            "max_new_tokens": 8,
            "n_bootstrap": 10000,
        },
    ),
)

SETUP_CELL = '''\
# Cell 1: setup. Generated by scripts/build_notebooks.py; keep identical across notebooks.
EXP = "{exp}"
EXP_CONFIG: dict = {exp_config}  # experiment parameters; part of the resume hash
SEED = 0
GITHUB_OWNER = "{owner}"
REPO_NAME = "{repo}"
BRANCH = "main"
REPO_DIR = "/content/{repo}"

import os, subprocess, sys
from google.colab import drive

# 1. Clone or update the (public) repo to the latest BRANCH.
def _git(*args: str, cwd: str | None = None) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {{args[0]}} failed:\\n{{r.stdout}}{{r.stderr}}")
    return r.stdout.strip()

if os.path.isdir(os.path.join(REPO_DIR, ".git")):
    _git("fetch", "origin", BRANCH, cwd=REPO_DIR)
    _git("reset", "--hard", "FETCH_HEAD", cwd=REPO_DIR)
else:
    _git("clone", "--branch", BRANCH, f"https://github.com/{{GITHUB_OWNER}}/{{REPO_NAME}}.git", REPO_DIR)

# 2. Pinned requirements (torch/numpy/scipy come from the Colab image; see requirements-colab.txt).
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{{REPO_DIR}}/requirements-colab.txt"], check=True)
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
# Re-running this cell after a pull must not keep stale repo modules in memory.
for _name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[_name]

from src.common.env import collect_env, git_commit
from src.common.gpu import detect_gpu, torch_dtype
from src.common.io import save_json
from src.common.paths import DRIVE_MOUNT, make_timestamp, resolve_run_dir
from src.common.seeding import seed_everything

# 3. Seeds (before any CUDA op), GPU and dtype.
seed_everything(SEED)
GPU = detect_gpu()
if GPU["warning"]:
    print(GPU["warning"])
DTYPE = torch_dtype(GPU["dtype"])

# 4. Drive and the (possibly resumed) run directory.
drive.mount(str(DRIVE_MOUNT))
CONFIG = {{"exp": EXP, "seed": SEED, "dtype": GPU["dtype"], **EXP_CONFIG}}
RUN_DIR, RESUMED = resolve_run_dir(EXP, CONFIG)

# 5. Versions, GPU and commit, logged per session (a resumed run can span several).
ENV = {{**collect_env(), "gpu": GPU["gpu_name"], "dtype": GPU["dtype"], "git_commit": git_commit(REPO_DIR), "seed": SEED}}
save_json(RUN_DIR / "sessions" / f"{{make_timestamp()}}.json", ENV)
METRICS: dict = {{}}  # filled by the stage cells; reported by the final cell
print(f"{{'Resuming' if RESUMED else 'New run'}}: {{RUN_DIR}}")
print(f"GPU={{GPU['gpu_name']}} dtype={{GPU['dtype']}} commit={{ENV['git_commit'][:8]}}")
'''

STAGE_CELL = '''\
# Stage {i}: {name}
# Cache every intermediate result under RUN_DIR with src.common.io.cached_* so a
# reconnect skips finished work. Put headline numbers into METRICS.
raise NotImplementedError("Stage {i} ({name}) is not implemented yet.")
'''

FINAL_CELL = '''\
# Final cell: ONE compact JSON summary (all metrics + Go/No-Go verdict).
from {criteria_module} import {criteria_fn} as decide
from src.common.summary import build_summary, finalize_run

VERDICT, REASON = decide(METRICS)
print(finalize_run(RUN_DIR, build_summary(EXP, str(RUN_DIR), METRICS, VERDICT, REASON, ENV)))
'''


def _lines(text: str) -> list[str]:
    lines = text.splitlines(keepends=True)
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1].rstrip("\n")
    return lines


def _code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(text)}


def _markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def split_cells(text: str) -> list[str]:
    """Split a percent-format file on '# %%' lines; each cell keeps its title as a comment."""
    cells: list[str] = []
    current: list[str] | None = None
    for line in text.splitlines(keepends=True):
        if line.startswith("# %%"):
            if current is not None:
                cells.append("".join(current).strip("\n") + "\n")
            current = ["# " + line[4:].strip() + "\n"]
        elif current is not None:
            current.append(line)
    if current is not None:
        cells.append("".join(current).strip("\n") + "\n")
    return cells


def stage_cells(spec: NotebookSpec) -> list[str]:
    if spec.cells_file.exists():
        cells = split_cells(spec.cells_file.read_text(encoding="utf-8"))
        if not cells:
            raise ValueError(f"{spec.cells_file} contains no '# %%' cells")
        return cells
    return [STAGE_CELL.format(i=i, name=name) for i, name in enumerate(spec.stages, start=1)]


def setup_cell(spec: NotebookSpec) -> str:
    config = pprint.pformat(spec.exp_config, sort_dicts=False, width=100) if spec.exp_config else "{}"
    return SETUP_CELL.format(exp=spec.exp, exp_config=config, owner=GITHUB_OWNER, repo=REPO_NAME)


def build_notebook(spec: NotebookSpec) -> dict:
    cells = [
        _markdown(f"# {spec.title}\n\nOutputs: `/content/drive/MyDrive/thesis_smoketests/{spec.exp}/<timestamp>/`"),
        _code(setup_cell(spec)),
        *(_code(c) for c in stage_cells(spec)),
        _code(FINAL_CELL.format(criteria_module=spec.criteria.split(":")[0], criteria_fn=spec.criteria.split(":")[1])),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite existing notebooks")
    args = parser.parse_args()
    NOTEBOOK_DIR.mkdir(exist_ok=True)
    for spec in SPECS:
        path = NOTEBOOK_DIR / spec.filename
        if path.exists() and not args.force:
            print(f"skip (exists): {path.name}")
            continue
        path.write_text(json.dumps(build_notebook(spec), indent=1) + "\n", encoding="utf-8")
        print(f"wrote: {path.name}")


if __name__ == "__main__":
    main()
