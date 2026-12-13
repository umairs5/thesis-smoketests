"""Notebook 01 diagnostic: where does each curve's feature error come from, and does the
high-resolution model hold once quantization errors are made independent?

1. Attribution: proposed and log at each B, quantizing one intensity octave at a time (all other
   pixels exact); measured vs predicted D(g) restricted to that octave.
2. Subtractive dither: proposed, log and gamma with errors independent across pixels by
   construction (the model's assumption). Diagnostic only, not a competing method.
Changes neither the run's summary nor its verdict.

Run in Colab after notebook 01 (Drive mounted, requirements installed):
  python scripts/attribute_compander.py --run-dir <RUN_DIR> --pascalraw-dir <PASCALRAW_DIR>
Per-image results are cached per condition in <RUN_DIR>/attribution/ (resumable; non-finite entries
and conditions matching --recompute-prefix are recomputed); the summary goes to
<RUN_DIR>/attribution.json and is printed as one JSON line.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common.io import load_json, load_npz, save_json  # noqa: E402
from src.compander.channels import CHANNELS, expand_to_channels  # noqa: E402
from src.compander.curves import Curve, proposed_curve  # noqa: E402
from src.compander.diagnostics import (  # noqa: E402
    octave_regions,
    region_lut,
    region_mask,
    subtractive_dither,
    summarize_attribution,
)
from src.compander.evaluate import GroupCurves, apply_luts, plane_luts, predicted_total_distortion  # noqa: E402
from src.compander.pipeline import eval_reconstructions  # noqa: E402
from src.compander.records import ImageRecord, record_from_nef  # noqa: E402

Encoder = Callable[[Tensor], Tensor]
ATTRIBUTION_CURVES = ["proposed", "log"]
DITHER_CURVES = ["proposed", "log", "gamma"]


def load_calibration(run_dir: Path, k_main: int, bits: list[int]) -> tuple[dict[tuple[str, int], GroupCurves], dict, dict, bool, int]:
    """The exact curves notebook 01 tested (log/gamma as selected on calibration), plus S and p."""
    cal = load_npz(run_dir / "calibration_summary.npz")
    selected = load_json(run_dir / "summary.json")["metrics"]["selected_on_calibration"]
    groups = [k.removeprefix("p_") for k in cal if k.startswith("p_")]
    s = {g: cal[f"S_K{k_main}_{g}"] for g in groups}
    p = {g: cal[f"p_{g}"] for g in groups}
    for g in groups:
        if not np.array_equal(proposed_curve(s[g], p[g]).y, cal[f"curve_proposed_{g}"]):
            raise ValueError(f"saved proposed curve for {g} does not match S_K{k_main} and p (wrong k_main?)")
    curves = {}
    for label in sorted(set(ATTRIBUTION_CURVES) | set(DITHER_CURVES)):
        for b in bits:
            name = selected[str(b)][label] if label in ("log", "gamma") else label
            curves[(label, b)] = {g: Curve(name, cal[f"curve_{name}_{g}"]) for g in groups}
    return curves, s, p, "G" in groups, len(p[groups[0]])


def predictions(
    curves: dict[tuple[str, int], GroupCurves], s: dict, p: dict, regions: list[tuple[int, int]],
    bits: list[int], share_green: bool, n_bins: int,
) -> dict[str, float]:
    out = {}
    for (label, b), gc in curves.items():
        out[f"{label}@B{b}"] = predicted_total_distortion(gc, s, p, b, share_green)
        for j, (lo, hi) in enumerate(regions):
            masked = {g: v * region_mask(n_bins, lo, hi) for g, v in s.items()}
            out[f"region{j}:{label}@B{b}"] = predicted_total_distortion(gc, masked, p, b, share_green)
    return out


def image_attribution(
    record: ImageRecord,
    curves: dict[tuple[str, int], GroupCurves],
    regions: list[tuple[int, int]],
    bits: list[int],
    share_green: bool,
    n_bins: int,
    encoder: Encoder,
    device: torch.device,
    only: set[str] | None = None,
) -> dict:
    """[mse, cos] per condition; `only` restricts evaluation to those condition names."""
    levels = record.levels
    reconstruct: dict[str, Callable[[Tensor], Tensor]] = {}
    for b in bits:
        for label in ATTRIBUTION_CURVES:
            luts = plane_luts(curves[(label, b)], b, levels, share_green)
            for j, (lo, hi) in enumerate(regions):
                region = [region_lut(lut, levels[i], n_bins, lo, hi) for i, lut in enumerate(luts)]
                reconstruct[f"region{j}:{label}@B{b}"] = lambda codes, region=region: apply_luts(codes, region)
        for label in DITHER_CURVES:
            name = f"dither:{label}@B{b}"
            per_plane = expand_to_channels(curves[(label, b)], share_green)

            def dithered(codes: Tensor, name: str = name, per_plane: dict = per_plane, b: int = b) -> Tensor:
                gen = torch.Generator(device=codes.device).manual_seed(zlib.crc32(f"{record.image_id}|{name}".encode()))
                return torch.stack([
                    subtractive_dither(codes[i].float() / levels[i], per_plane[CHANNELS[i]], b, gen) for i in range(4)
                ])

            reconstruct[name] = dithered
    if only is not None:
        reconstruct = {n: f for n, f in reconstruct.items() if n in only}
    return eval_reconstructions(record, reconstruct, encoder, device)


def condition_names(regions: list[tuple[int, int]], bits: list[int]) -> list[str]:
    return [
        *(f"region{j}:{label}@B{b}" for b in bits for label in ATTRIBUTION_CURVES for j in range(len(regions))),
        *(f"dither:{label}@B{b}" for b in bits for label in DITHER_CURVES),
    ]


def stale_conditions(cached: dict[str, list[float]], names: list[str], recompute_prefix: str | None) -> list[str]:
    """Conditions missing from the cache, cached as non-finite, or forced by prefix."""
    return [
        n for n in names
        if n not in cached or not np.all(np.isfinite(cached[n])) or (recompute_prefix and n.startswith(recompute_prefix))
    ]


def run(
    run_dir: Path,
    load_record: Callable[[str], ImageRecord],
    encoder: Encoder,
    device: torch.device,
    bits: list[int],
    k_main: int,
    n_resamples: int = 10_000,
    recompute_prefix: str | None = None,
) -> dict:
    curves, s, p, share_green, n_bins = load_calibration(run_dir, k_main, bits)
    regions = octave_regions(n_bins)
    test_ids = load_json(run_dir / "split.json")["test"]
    names = condition_names(regions, bits)
    per_image = {}
    for n, image_id in enumerate(test_ids):
        path = run_dir / "attribution" / f"{image_id}.json"
        cached = load_json(path) if path.exists() else {}
        todo = stale_conditions(cached, names, recompute_prefix)
        if todo:
            cached.update(image_attribution(
                load_record(image_id), curves, regions, bits, share_green, n_bins, encoder, device, set(todo)
            ))
            save_json(path, cached)
        per_image[image_id] = cached
        if (n + 1) % 25 == 0:
            print(f"  {n + 1}/{len(test_ids)}", flush=True)
    test_results = {i: load_json(run_dir / "test" / f"{i}.json") for i in test_ids}
    summary = summarize_attribution(
        per_image, test_results, predictions(curves, s, p, regions, bits, share_green, n_bins),
        regions, ATTRIBUTION_CURVES, DITHER_CURVES, bits, n_resamples,
    )
    save_json(run_dir / "attribution.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pascalraw-dir", type=Path, required=True)
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 6])
    parser.add_argument("--k-main", type=int, default=8)
    parser.add_argument("--token", default="patch")
    parser.add_argument("--recompute-prefix", default=None, help='e.g. "dither:" to redo every dither condition')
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
        encoder, device, args.bits, args.k_main, recompute_prefix=args.recompute_prefix,
    )
    print(json.dumps(summary, separators=(",", ":")))


if __name__ == "__main__":
    main()
