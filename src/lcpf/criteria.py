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


def decide_main(metrics: dict[str, Any]) -> tuple[Verdict, str]:
    raise NotImplementedError("D2 main-test criteria are not implemented yet (Prompt 6).")
