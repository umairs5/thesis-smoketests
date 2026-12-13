"""Reuse per-item predictions from a finished D2 run (e.g. notebook 04's A and B in notebook 05).

Reuse is allowed only when the answers would be the same: identical items, the same condition
definitions and instrument settings, and the same GPU and dtype (greedy decoding is
deterministic per hardware, not across T4 fp16 and L4 bf16). Anything else raises.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common.io import JsonlStore, load_json

INSTRUMENT_KEYS = ("model", "min_pixels", "max_pixels", "decoding", "fisheye")


def reference_env_matches(ref_dir: Path, gpu: str, dtype: str) -> bool:
    """True when the finished run in `ref_dir` used this GPU and dtype (so its answers are reproducible here)."""
    env = load_json(ref_dir / "summary.json")["env"]
    return (env["gpu"], env["dtype"]) == (gpu, dtype)


def load_reference_predictions(
    ref_dir: Path,
    names: list[str],
    item_ids: list[str],
    conditions: dict[str, dict[str, Any]],
    instrument: dict[str, Any],
    gpu: str,
    dtype: str,
    preds_subdir: str = "",
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per-item records of `names` from the finished run in `ref_dir`, after checking it matches.

    preds_subdir: where the run keeps preds_<name>.jsonl (notebook 05: "test")."""
    summary = load_json(ref_dir / "summary.json")
    env, metrics = summary["env"], summary["metrics"]
    problems = []
    if (env["gpu"], env["dtype"]) != (gpu, dtype):
        problems.append(f"reference ran on {env['gpu']}/{env['dtype']}, this session is {gpu}/{dtype}")
    if load_json(ref_dir / "items.json") != item_ids:
        problems.append("reference items differ from this run's test items")
    for name in names:
        if metrics["conditions"].get(name) != conditions[name]:
            problems.append(f"condition {name}: reference {metrics['conditions'].get(name)} != {conditions[name]}")
    for key in INSTRUMENT_KEYS:
        if metrics.get(key) != instrument[key]:
            problems.append(f"{key}: reference {metrics.get(key)!r} != {instrument[key]!r}")
    if problems:
        raise ValueError(f"cannot reuse predictions from {ref_dir}: " + "; ".join(problems)
                         + ". Run on the reference's GPU, or set reference_run to None to recompute them.")
    out = {}
    for name in names:
        records = JsonlStore(ref_dir / preds_subdir / f"preds_{name}.jsonl").records
        missing = [i for i in item_ids if i not in records]
        if missing:
            raise KeyError(f"reference {name} lacks {len(missing)} items, e.g. {missing[:3]}")
        out[name] = {i: records[i] for i in item_ids}
    return out
