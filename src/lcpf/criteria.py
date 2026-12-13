"""Go/No-Go decisions for D2. Must mirror CLAUDE.md § Go/No-Go criteria exactly."""

from __future__ import annotations

from typing import Any

from src.common.summary import Verdict

INSTRUMENT_MIN_CHANGED = 0.30  # ViT width mirroring must change >= 30% of left/right answers
INSTRUMENT_REFERENCE_3B = 0.470  # arXiv 2611.14060, Qwen2.5-VL-3B (context only)


def decide_instrument(metrics: dict[str, Any]) -> tuple[Verdict, str]:
    """Notebook 03: GO (hook is live) iff mirror_w on the ViT changes >= 30% of answers."""
    changed = metrics["vs_default"]["mirror_w_vit"]["answer_changed_rate"]
    llm = metrics["vs_default"]["mirror_w_llm"]["answer_changed_rate"]
    facts = (f"ViT mirror changed {changed:.1%} of answers (threshold {INSTRUMENT_MIN_CHANGED:.0%}, "
             f"reference {INSTRUMENT_REFERENCE_3B:.1%}); LLM mirror changed {llm:.1%}")
    if changed >= INSTRUMENT_MIN_CHANGED:
        return "GO", facts
    return "NO-GO", f"STOP, the ViT position hook is not live: {facts}"


MAIN_MIN_GAP = 0.05  # G = Acc(clean) − Acc(fisheye) must be >= 5 pp for the test to mean anything
MAIN_GO_RECOVERY = 0.25
MAIN_STRONG_RECOVERY = 0.50
MAIN_ALPHA = 0.05  # McNemar, best LCPF vs fisheye
MAIN_NULL_BAND = 0.01  # all LCPF conditions within ±1 pp of fisheye -> NO-GO


def decide_main(metrics: dict[str, Any]) -> tuple[Verdict, str]:
    """Notebook 04 (Prompt 6). NO-GO: G < 5 pp or every LCPF condition within ±1 pp of B.
    STRONG-GO: recovery >= 50% and p < 0.05. GO: recovery >= 25% and p < 0.05. Else BORDERLINE."""
    gap = metrics["fisheye_gap"]["all"]["point"]
    best = metrics["best_lcpf"]
    recovery = metrics["recovery"]["all"]
    p = metrics["vs_fisheye"][best]["mcnemar_p"]
    diffs = {c: metrics["vs_fisheye"][c]["accuracy_diff"]["point"] for c in metrics["lcpf_conditions"]}
    rec = "n/a" if recovery is None else f"{recovery:.1%}"
    facts = f"G={gap * 100:.1f} pp, best LCPF={best} ({diffs[best] * 100:+.1f} pp vs fisheye, McNemar p={p:.3g}), recovery={rec}"
    if gap < MAIN_MIN_GAP:
        return "NO-GO", f"fisheye gap below {MAIN_MIN_GAP * 100:.0f} pp: {facts}"
    if all(abs(d) <= MAIN_NULL_BAND for d in diffs.values()):
        return "NO-GO", f"every LCPF condition within ±{MAIN_NULL_BAND * 100:.0f} pp of fisheye: {facts}"
    if p < MAIN_ALPHA and recovery >= MAIN_STRONG_RECOVERY:
        return "STRONG-GO", facts
    if p < MAIN_ALPHA and recovery >= MAIN_GO_RECOVERY:
        return "GO", facts
    return "BORDERLINE", f"{facts}. Per Prompt 6: write (do not run) the LoRA probe script; Umair decides"


LORA_MIN_DIFF = 0.01  # adapted LCPF must beat adapted default by more than 1 pp


def decide_lora(metrics: dict[str, Any]) -> tuple[Verdict, str]:
    """Notebook 06 (LoRA probe; rule proposed 2026-12-13, to be confirmed before the run).

    GO: after adaptation LCPF beats both default and FishRoPE positions (paired diff > 0, McNemar p < 0.05
    for each). NO-GO: adapted LCPF is not more than 1 pp above adapted default. Otherwise BORDERLINE.
    """
    vs_def = metrics["comparisons"]["adapted:lcpf_vs_default"]
    vs_fish = metrics["comparisons"]["adapted:lcpf_vs_fishrope"]
    d_def, p_def = vs_def["accuracy_diff"]["point"], vs_def["mcnemar_p"]
    d_fish, p_fish = vs_fish["accuracy_diff"]["point"], vs_fish["mcnemar_p"]
    facts = (f"adapted LCPF vs default {d_def * 100:+.1f} pp (p={p_def:.3g}), "
             f"vs FishRoPE {d_fish * 100:+.1f} pp (p={p_fish:.3g})")
    if d_def <= LORA_MIN_DIFF:
        return "NO-GO", f"adapted LCPF is not > {LORA_MIN_DIFF * 100:.0f} pp above adapted default: {facts}"
    if d_def > 0 and p_def < MAIN_ALPHA and d_fish > 0 and p_fish < MAIN_ALPHA:
        return "GO", facts
    return "BORDERLINE", facts


TANGENT_NEAR_F = 0.02  # best candidate within 2 pp of rectified (F) overall
TANGENT_EDGE_GAIN = 0.05  # and >= 5 pp above F on the edge slice
TANGENT_MIN_GAIN = 0.05  # NO-GO below 5 pp over fisheye (B) overall


def decide_tangent(metrics: dict[str, Any]) -> tuple[Verdict, str]:
    """Notebook 08 (rule set by Umair 2026-12-14). Best = most accurate of the candidates (G_grid, G_esa, H_lcpf).

    NO-GO: best gains < 5 pp over B overall. GO: best within 2 pp of F overall AND >= 5 pp above F on the edge
    slice (θ > 60° if object boxes exist, else the Rectification-Drop slice). Otherwise BORDERLINE.
    Note: on the Rectification-Drop slice F is 0% by construction, so the edge condition is nearly automatic
    there; the binding test is "within 2 pp of F overall".
    """
    best = metrics["best_candidate"]
    acc = {c: a["all"]["point"] for c, a in metrics["accuracy"].items()}
    fisheye, rectified = metrics["fisheye_condition"], metrics["rectified_condition"]
    edge = metrics["edge_slice"]
    edge_best, edge_f = edge["accuracy"][best], edge["accuracy"][rectified]
    gain_b, gap_f = acc[best] - acc[fisheye], acc[best] - acc[rectified]
    facts = (f"best={best} {acc[best]:.1%}: {gain_b * 100:+.1f} pp vs B, {gap_f * 100:+.1f} pp vs F overall; "
             f"edge slice ({edge['name']}, n={edge['n']}): {edge_best:.1%} vs F {edge_f:.1%}")
    if gain_b < TANGENT_MIN_GAIN:
        return "NO-GO", f"best candidate gains < {TANGENT_MIN_GAIN * 100:.0f} pp over B: {facts}"
    if gap_f >= -TANGENT_NEAR_F and edge_best - edge_f >= TANGENT_EDGE_GAIN:
        return "GO", facts
    return "BORDERLINE", facts
