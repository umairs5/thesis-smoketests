"""Metrics for D2 runs: accuracy, answer changes between conditions, paired tests."""

from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np

from src.common.stats import bootstrap_ci, mcnemar, paired_bootstrap_diff_ci
from src.lcpf.data import LETTERS, MCItem, relation_side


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


def task_group(item: MCItem) -> str:
    """Reporting group: CV-Bench task (cvbench_relation / cvbench_count) or whatsup."""
    return f"cvbench_{item.task.lower()}" if item.benchmark == "cvbench" else item.benchmark


def main_metrics(
    items: list[MCItem],
    runs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    clean: str,
    fisheye: str,
    lcpf: list[str],
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Notebook 04 analysis.

    - accuracy per condition, overall and per task group (bootstrap CI, unparsable count);
    - every condition vs `fisheye` (B): paired accuracy difference (CI) and McNemar;
    - fisheye gap G = Acc(clean) − Acc(fisheye) (paired CI), overall and per group;
    - best LCPF condition (highest overall accuracy) and recovery = (Acc(best) − Acc(B)) / G;
    - damage split (replaces θ-bins: no object boxes in either benchmark): among items correct on
      clean but wrong on fisheye, the share the best LCPF answers correctly; among items correct on
      both, the share it gets wrong.
    """
    if not lcpf or any(c not in runs for c in [clean, fisheye, *lcpf]):
        raise KeyError(f"runs must contain {clean}, {fisheye} and the LCPF conditions {lcpf}")
    arrays = {c: condition_arrays(items, r) for c, r in runs.items()}
    groups = {g: np.array([task_group(it) == g for it in items]) for g in sorted({task_group(it) for it in items})}
    subsets = {"all": np.ones(len(items), dtype=bool), **groups}
    correct = {c: corr.astype(float) for c, (_, corr) in arrays.items()}

    def diff(a: str, b: str, mask: np.ndarray) -> dict[str, float]:
        return paired_bootstrap_diff_ci(correct[a][mask], correct[b][mask], n_resamples=n_resamples, seed=seed).as_dict()

    out: dict[str, Any] = {
        "n_items": len(items),
        "n_by_group": {g: int(m.sum()) for g, m in groups.items()},
        "lcpf_conditions": list(lcpf),
        "accuracy": {
            c: {s: accuracy_summary(corr[m], pred[m], n_resamples, seed) for s, m in subsets.items()}
            for c, (pred, corr) in arrays.items()
        },
        "vs_fisheye": {},
        "fisheye_gap": {s: diff(clean, fisheye, m) for s, m in subsets.items()},
    }
    for cond in runs:
        if cond == fisheye:
            continue
        test = mcnemar(arrays[cond][1], arrays[fisheye][1])
        out["vs_fisheye"][cond] = {
            "accuracy_diff": diff(cond, fisheye, subsets["all"]),
            "mcnemar_p": test.p_value,
            "n_cond_only_correct": test.n_a_only,
            "n_fisheye_only_correct": test.n_b_only,
        }
    best = best_by_accuracy(items, runs, lcpf)
    out["best_lcpf"] = best
    out["recovery"] = {}
    for s, m in subsets.items():
        gap = correct[clean][m].mean() - correct[fisheye][m].mean()
        out["recovery"][s] = None if gap == 0 else float((correct[best][m].mean() - correct[fisheye][m].mean()) / gap)
    a, b, l = (arrays[c][1] for c in (clean, fisheye, best))
    damaged, intact = a & ~b, a & b
    out["damage_split"] = {
        "n_damaged_by_fisheye": int(damaged.sum()),
        "best_lcpf_fixes": None if not damaged.any() else float(l[damaged].mean()),
        "n_intact": int(intact.sum()),
        "best_lcpf_breaks": None if not intact.any() else float(1.0 - l[intact].mean()),
    }
    return out


def best_by_accuracy(items: list[MCItem], runs: Mapping[str, Mapping[str, Mapping[str, Any]]], names: list[str]) -> str:
    """Condition with the highest accuracy over `items`; ties go to the earliest name in `names`."""
    if not names:
        raise ValueError("no conditions to choose from")
    acc = {n: condition_arrays(items, runs[n])[1].mean() for n in names}
    return max(names, key=lambda n: (acc[n], -names.index(n)))


def paired_comparison(
    items: list[MCItem], runs: Mapping[str, Mapping[str, Mapping[str, Any]]], a: str, b: str,
    n_resamples: int = 10_000, seed: int = 0,
) -> dict[str, Any]:
    """Acc(a) − Acc(b) on the same items (paired bootstrap CI) and McNemar."""
    ca, cb = condition_arrays(items, runs[a])[1], condition_arrays(items, runs[b])[1]
    test = mcnemar(ca, cb)
    return {
        "accuracy_diff": paired_bootstrap_diff_ci(ca.astype(float), cb.astype(float), n_resamples=n_resamples, seed=seed).as_dict(),
        "mcnemar_p": test.p_value,
        f"n_{a}_only_correct": test.n_a_only,
        f"n_{b}_only_correct": test.n_b_only,
    }


LORA_PAIRS = (("lcpf", "default"), ("lcpf", "fishrope"), ("fishrope", "default"))


def lora_metrics(
    items: list[MCItem],
    runs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    arms: list[str],
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Notebook 06: runs keyed "zeroshot:<arm>" / "adapted:<arm>" on the same items.

    Accuracy per run (overall and per task group); paired comparisons between arms in each phase
    (LORA_PAIRS); and the adaptation gain of each arm (adapted vs zero-shot).
    """
    expected = {f"{phase}:{arm}" for phase in ("zeroshot", "adapted") for arm in arms}
    if set(runs) != expected:
        raise KeyError(f"runs {sorted(runs)} != {sorted(expected)}")
    groups = {g: np.array([task_group(it) == g for it in items]) for g in sorted({task_group(it) for it in items})}
    subsets = {"all": np.ones(len(items), dtype=bool), **groups}
    accuracy = {}
    for name in sorted(runs):
        pred, correct = condition_arrays(items, runs[name])
        accuracy[name] = {s: accuracy_summary(correct[m], pred[m], n_resamples, seed) for s, m in subsets.items()}
    comparisons = {
        f"{phase}:{a}_vs_{b}": paired_comparison(items, runs, f"{phase}:{a}", f"{phase}:{b}", n_resamples, seed)
        for phase in ("zeroshot", "adapted") for a, b in LORA_PAIRS if a in arms and b in arms
    }
    gains = {arm: paired_comparison(items, runs, f"adapted:{arm}", f"zeroshot:{arm}", n_resamples, seed) for arm in arms}
    fmt = {name: {s: format_stats([it for it, keep in zip(items, m) if keep], runs[name]) for s, m in subsets.items()}
           for name in sorted(runs)}
    drift = {arm: {k: fmt[f"adapted:{arm}"]["all"][k] - fmt[f"zeroshot:{arm}"]["all"][k]
                   for k in ("unparsable_rate", "strict_format_rate", "mean_answer_chars")} for arm in arms}
    return {"n_items": len(items), "accuracy": accuracy, "comparisons": comparisons, "adaptation_gain": gains,
            "answer_format": fmt, "format_drift_adapted_minus_zeroshot": drift}


STRICT_ANSWER = re.compile(rf"^\(?[{LETTERS}]\)?\.?$")  # the bare option letter the prompt asks for


def format_stats(items: list[MCItem], records: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    """Answer-format health: unparsable rate, strict-format rate (the raw answer is only the option letter,
    e.g. "B", "(B)", "B.", as the prompt asks) and mean raw answer length in characters."""
    if not items:
        raise ValueError("no items")
    raws = [str(records[it.item_id]["raw"]).strip() for it in items]
    return {
        "n": len(items),
        "unparsable_rate": float(np.mean([records[it.item_id]["pred"] is None for it in items])),
        "strict_format_rate": float(np.mean([bool(STRICT_ANSWER.match(r)) for r in raws])),
        "mean_answer_chars": float(np.mean([len(r) for r in raws])),
    }


def tangent_metrics(
    items: list[MCItem],
    runs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    clean: str,
    fisheye: str,
    rectified: str,
    candidates: list[str],
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Notebook 08: accuracy per condition (overall, per task group); every candidate vs fisheye (B) and vs
    rectified (F), paired; the best candidate; and the Rectification-Drop slice (clean correct, F wrong)."""
    needed = [clean, fisheye, rectified, *candidates]
    if not candidates or any(c not in runs for c in needed):
        raise KeyError(f"runs must contain {needed}")
    arrays = {c: condition_arrays(items, runs[c]) for c in needed}
    groups = {g: np.array([task_group(it) == g for it in items]) for g in sorted({task_group(it) for it in items})}
    subsets = {"all": np.ones(len(items), dtype=bool), **groups}
    drop = arrays[clean][1] & ~arrays[rectified][1]
    out: dict[str, Any] = {
        "n_items": len(items),
        "n_by_group": {g: int(m.sum()) for g, m in groups.items()},
        "candidates": list(candidates),
        "accuracy": {c: {s: accuracy_summary(corr[m], pred[m], n_resamples, seed) for s, m in subsets.items()}
                     for c, (pred, corr) in arrays.items()},
        "vs_fisheye": {c: paired_comparison(items, runs, c, fisheye, n_resamples, seed) for c in [rectified, *candidates]},
        "vs_rectified": {c: paired_comparison(items, runs, c, rectified, n_resamples, seed) for c in [fisheye, *candidates]},
        "best_candidate": best_by_accuracy(items, runs, list(candidates)),
    }
    out["rectification_drop_slice"] = {
        "definition": f"{clean} correct and {rectified} wrong",
        "n": int(drop.sum()),
        "accuracy": {c: (accuracy_summary(arrays[c][1][drop], arrays[c][0][drop], n_resamples, seed) if drop.any() else None)
                     for c in needed},
    }
    return out
