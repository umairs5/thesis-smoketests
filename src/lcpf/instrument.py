"""Metrics for D2 runs: accuracy, answer changes between conditions, paired tests."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.common.stats import bootstrap_ci, mcnemar
from src.lcpf.data import MCItem, relation_side


def condition_arrays(items: list[MCItem], records: Mapping[str, Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """(predicted index, −1 if unparsable; correct) aligned with `items`. Raises if an item is missing."""
    missing = [it.item_id for it in items if it.item_id not in records]
    if missing:
        raise KeyError(f"{len(missing)} items have no prediction, e.g. {missing[:3]}")
    pred = np.array([-1 if records[it.item_id]["pred"] is None else records[it.item_id]["pred"] for it in items])
    correct = np.array([bool(records[it.item_id]["correct"]) for it in items])
    return pred, correct


def accuracy_summary(correct: np.ndarray, pred: np.ndarray, n_resamples: int, seed: int) -> dict[str, float]:
    return {**bootstrap_ci(correct.astype(float), n_resamples=n_resamples, seed=seed).as_dict(),
            "n": int(len(correct)), "unparsable": int(np.sum(pred < 0))}


def side_flip_rate(items: list[MCItem], pred_a: np.ndarray, pred_b: np.ndarray) -> float | None:
    """Among items where both conditions picked a left/right option, how often the side differs."""
    flips, n = 0, 0
    for it, a, b in zip(items, pred_a, pred_b):
        if a < 0 or b < 0:
            continue
        sa, sb = relation_side(it.choices[a]), relation_side(it.choices[b])
        if sa is None or sb is None:
            continue
        n += 1
        flips += sa != sb
    return None if n == 0 else flips / n


def instrument_metrics(
    items: list[MCItem],
    runs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    reference: str = "default",
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Per-condition accuracy (CI, unparsable count) and, vs `reference`: fraction of changed answers,
    left/right side-flip rate and McNemar on correctness."""
    arrays = {c: condition_arrays(items, r) for c, r in runs.items()}
    ref_pred, ref_correct = arrays[reference]
    out: dict[str, Any] = {"n_items": len(items), "accuracy": {}, "vs_" + reference: {}}
    for cond, (pred, correct) in arrays.items():
        out["accuracy"][cond] = accuracy_summary(correct, pred, n_resamples, seed)
        if cond == reference:
            continue
        test = mcnemar(correct, ref_correct)
        out["vs_" + reference][cond] = {
            "answer_changed_rate": float(np.mean(pred != ref_pred)),
            "side_flip_rate": side_flip_rate(items, ref_pred, pred),
            "mcnemar_p": test.p_value,
            "n_cond_only_correct": test.n_a_only,
            "n_reference_only_correct": test.n_b_only,
        }
    return out
