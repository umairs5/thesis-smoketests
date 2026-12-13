"""Notebook 01 diagnostic: is the proposed curve's high-bit deficit caused by floored bins?

For every test image it re-encodes with the proposed curve, except that pixels in floored bins
(calibration S·p = 0, slope = eps) pass through unquantized, and reports where the B = 6 excess
over log comes from. Diagnostic only: it changes neither the run's summary nor its verdict.

Run in Colab after notebook 01 (Drive mounted, requirements installed, repo on sys.path):
  python scripts/diagnose_compander.py --run-dir <RUN_DIR> --pascalraw-dir <PASCALRAW_DIR>
Per-image results are cached in <RUN_DIR>/diagnostics/ (resumable); the summary goes to
<RUN_DIR>/diagnostics.json and is printed as one JSON line.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.io import cached_json, load_json, load_npz, save_json  # noqa: E402
from src.compander.channels import CHANNELS, expand_to_channels  # noqa: E402
from src.compander.curves import Curve, proposed_curve  # noqa: E402
from src.compander.diagnostics import (  # noqa: E402
    passthrough_lut,
    proposed_floored_bins,
    summarize_diagnostics,
    unclipped_floored_share,
)
from src.compander.evaluate import plane_luts  # noqa: E402
from src.compander.pipeline import eval_record  # noqa: E402
from src.compander.records import ImageRecord, central_square, code_indices, record_from_nef  # noqa: E402

Encoder = Callable[[torch.Tensor], torch.Tensor]


def load_proposed(run_dir: Path, k_main: int) -> tuple[dict[str, Curve], dict[str, np.ndarray], bool, int]:
    """Proposed curves and their floored bins from calibration_summary.npz (checked against S and p)."""
    cal = load_npz(run_dir / "calibration_summary.npz")
    groups = [k.removeprefix("p_") for k in cal if k.startswith("p_")]
    curves, floored = {}, {}
    for g in groups:
        s, p = cal[f"S_K{k_main}_{g}"], cal[f"p_{g}"]
        curves[g] = Curve("proposed", cal[f"curve_proposed_{g}"])
        if not np.array_equal(proposed_curve(s, p).y, curves[g].y):
            raise ValueError(f"saved proposed curve for {g} does not match S_K{k_main} and p (wrong k_main?)")
        floored[g] = proposed_floored_bins(s, p)
    return curves, floored, "G" in groups, len(cal[f"p_{groups[0]}"])


def image_diagnostics(
    record: ImageRecord,
    curves: dict[str, Curve],
    floored: dict[str, np.ndarray],
    share_green: bool,
    n_bins: int,
    bits: list[int],
    encoder: Encoder,
    device: torch.device,
) -> dict:
    central = central_square(code_indices(record))
    gains = (record.wb_rgb[0], record.wb_rgb[1], record.wb_rgb[1], record.wb_rgb[2])
    per_plane = expand_to_channels(floored, share_green)
    share = {
        name: unclipped_floored_share(central[i], record.levels[i], n_bins, per_plane[name], float(gains[i]))
        for i, name in enumerate(CHANNELS)
    }
    conditions = {
        f"proposed_passthrough@B{b}": [
            passthrough_lut(lut, record.levels[i], n_bins, per_plane[CHANNELS[i]])
            for i, lut in enumerate(plane_luts(curves, b, record.levels, share_green))
        ]
        for b in bits
    }
    return {"wb": [float(v) for v in record.wb_rgb], "unclipped_floored_share": share,
            **eval_record(record, conditions, encoder, device)}


def run(
    run_dir: Path,
    load_record: Callable[[str], ImageRecord],
    encoder: Encoder,
    device: torch.device,
    bits: list[int],
    k_main: int,
) -> dict:
    curves, floored, share_green, n_bins = load_proposed(run_dir, k_main)
    test_ids = load_json(run_dir / "split.json")["test"]
    per_image = {}
    for n, image_id in enumerate(test_ids):
        per_image[image_id] = cached_json(
            run_dir / "diagnostics" / f"{image_id}.json",
            lambda image_id=image_id: image_diagnostics(
                load_record(image_id), curves, floored, share_green, n_bins, bits, encoder, device
            ),
        )
        if (n + 1) % 25 == 0:
            print(f"  {n + 1}/{len(test_ids)}", flush=True)
    test_results = {i: load_json(run_dir / "test" / f"{i}.json") for i in test_ids}
    summary = {
        "floored_bins": {g: [int(b) for b in np.flatnonzero(f)] for g, f in floored.items()},
        **summarize_diagnostics(per_image, test_results, bits),
    }
    save_json(run_dir / "diagnostics.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pascalraw-dir", type=Path, required=True)
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 5, 6])
    parser.add_argument("--k-main", type=int, default=8)
    parser.add_argument("--token", default="patch")
    args = parser.parse_args()
    if not (args.run_dir / "summary.json").exists():
        raise FileNotFoundError(f"{args.run_dir} has no summary.json; finish notebook 01 first")
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA GPU; run this in Colab on the L4")

    from src.compander.sensitivity import dinov2_encoder, load_dinov2

    torch.backends.cuda.matmul.allow_tf32 = False  # same fp32 instrument as notebook 01
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    encoder = dinov2_encoder(load_dinov2(device), args.token)
    summary = run(
        args.run_dir, lambda i: record_from_nef(args.pascalraw_dir / "raw" / f"{i}.nef"),
        encoder, device, args.bits, args.k_main,
    )
    print(json.dumps(summary, separators=(",", ":")))


if __name__ == "__main__":
    main()
