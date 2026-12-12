"""Go/No-Go decision for D2. Must mirror CLAUDE.md § Go/No-Go criteria exactly."""

from __future__ import annotations

from typing import Any

from src.common.summary import Verdict


def decide(metrics: dict[str, Any]) -> tuple[Verdict, str]:
    raise NotImplementedError(
        "D2 Go/No-Go criteria are not defined yet (CLAUDE.md § Go/No-Go criteria)."
    )
