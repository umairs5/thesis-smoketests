"""Go/No-Go decision for D1. Must mirror CLAUDE.md § Go/No-Go criteria exactly."""

from __future__ import annotations

from typing import Any

from src.common.summary import Verdict

GO_A_MIN_GAIN = 0.20  # proposed vs best of {log, best γ}, feature MSE, B = 4
NO_GO_MAX_GAIN = 0.10
RATIO_PER_BIT = 4.0  # 2^{-2B} => MSE(B) / MSE(B+1) = 4
RATIO_TOLERANCE = 0.30


def ratio_ok(ratio: float) -> bool:
    return RATIO_PER_BIT * (1 - RATIO_TOLERANCE) <= ratio <= RATIO_PER_BIT * (1 + RATIO_TOLERANCE)


def decide(metrics: dict[str, Any]) -> tuple[Verdict, str]:
    """GO = GO_A and GO_B; NO-GO = gain < 10%; anything else is BORDERLINE. Point estimates."""
    gain = metrics["gain_b4_vs_best_log_gamma"]["point"]
    r34 = metrics["theory"]["mse_ratio_3_4"]["point"]
    r45 = metrics["theory"]["mse_ratio_4_5"]["point"]
    go_a = gain >= GO_A_MIN_GAIN
    go_b = ratio_ok(r34) and ratio_ok(r45)
    facts = f"gain@B4={gain:.3f} (GO_A {'pass' if go_a else 'fail'}), ratios 3/4={r34:.2f}, 4/5={r45:.2f} (GO_B {'pass' if go_b else 'fail'})"
    if gain < NO_GO_MAX_GAIN:
        return "NO-GO", f"gain < {NO_GO_MAX_GAIN:.0%}: {facts}"
    if go_a and go_b:
        return "GO", facts
    return "BORDERLINE", facts


def decide_detection(metrics: dict[str, Any]) -> tuple[Verdict, str]:
    raise NotImplementedError("D1 detection criteria are not implemented yet (Prompt 3).")
