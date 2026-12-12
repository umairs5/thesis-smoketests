"""Per-stage wall-clock timing, printed and recorded into METRICS."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def stage_timer(name: str, store: dict[str, float]) -> Iterator[None]:
    """Print elapsed time for a stage and add it to store[name] (seconds, this session)."""
    start = time.perf_counter()
    print(f"[{name}] started")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        store[name] = round(store.get(name, 0.0) + elapsed, 1)
        print(f"[{name}] {elapsed / 60:.1f} min")
