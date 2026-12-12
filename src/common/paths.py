"""Drive layout and resumable run directories.

Layout: <DRIVE_ROOT>/<exp>/<timestamp>/
  config.json   written when the run is created; its hash identifies the run's config
  ...           intermediate caches (see common.io.cached_*)
  summary.json  written by the final cell; its presence marks the run as finished

Resume rule: if an unfinished run with the same config hash exists, reuse the
latest one (Colab disconnected mid-run); otherwise start a new timestamped run.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.common.io import load_json, save_json

DRIVE_MOUNT = Path("/content/drive")
DRIVE_ROOT = DRIVE_MOUNT / "MyDrive" / "thesis_smoketests"
DATA_ROOT = DRIVE_ROOT / "data"  # datasets shared across experiments
CONFIG_FILE = "config.json"
SUMMARY_FILE = "summary.json"
TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"


def make_timestamp(now: datetime | None = None) -> str:
    """UTC timestamp that sorts lexicographically in time order."""
    now = now or datetime.now(timezone.utc)
    return now.astimezone(timezone.utc).strftime(TIMESTAMP_FORMAT)


def config_hash(config: dict[str, Any]) -> str:
    """Stable 12-char hash of a JSON-serialisable config."""
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def is_finished(run_dir: Path) -> bool:
    return (run_dir / SUMMARY_FILE).exists()


def find_resumable_run(exp_root: Path, config: dict[str, Any]) -> Path | None:
    """Latest unfinished run under `exp_root` whose config hash matches, if any."""
    if not exp_root.exists():
        return None
    target = config_hash(config)
    candidates = [
        d
        for d in sorted(exp_root.iterdir())
        if d.is_dir()
        and (d / CONFIG_FILE).exists()
        and not is_finished(d)
        and config_hash(load_json(d / CONFIG_FILE)) == target
    ]
    return candidates[-1] if candidates else None


def resolve_run_dir(
    exp: str,
    config: dict[str, Any],
    root: Path = DRIVE_ROOT,
    now: datetime | None = None,
) -> tuple[Path, bool]:
    """Return (run_dir, resumed). Creates the run dir and its config.json if new."""
    exp_root = root / exp
    existing = find_resumable_run(exp_root, config)
    if existing is not None:
        return existing, True
    run_dir = exp_root / make_timestamp(now)
    if run_dir.exists():
        raise FileExistsError(f"run dir already exists: {run_dir}")
    save_json(run_dir / CONFIG_FILE, config)
    return run_dir, False
