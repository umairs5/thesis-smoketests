"""Atomic file IO and compute-once caching (Colab disconnects; Drive writes can be interrupted)."""

from __future__ import annotations

import json
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np


def save_json(path: Path, obj: Any) -> None:
    """Write JSON atomically (temp file + rename), creating parent dirs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def load_json(path: Path) -> Any:
    """Read JSON. Raises FileNotFoundError if absent."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a dict of arrays atomically as .npz."""
    if path.suffix != ".npz":
        raise ValueError(f"expected a .npz path, got {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    """Read a .npz fully into memory. Raises FileNotFoundError if absent."""
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def cached_json(path: Path, compute: Callable[[], Any]) -> Any:
    """Return the JSON at `path` if it exists, else compute, save, and return it."""
    if path.exists():
        return load_json(path)
    result = compute()
    save_json(path, result)
    return result


def cached_npz(path: Path, compute: Callable[[], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Return the arrays at `path` if they exist, else compute, save, and return them."""
    if path.exists():
        return load_npz(path)
    result = compute()
    save_npz(path, result)
    return result


# Some hosts (e.g. stacks.stanford.edu) never answer the default "Python-urllib" User-Agent.
USER_AGENT = "thesis-smoketests/0.1 (+https://github.com/umairs5/thesis-smoketests)"


def download_file(url: str, target: Path, timeout: float = 120.0) -> None:
    """Download `url` to `target` atomically (via a .part file), with a descriptive User-Agent."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f, length=8 * 2**20)
    os.replace(tmp, target)


class JsonlStore:
    """Append-only per-item records keyed by `key_field`; resumable across Colab sessions.

    A last line cut off by a crash mid-write is dropped (and reported) on load; any other
    malformed line raises.
    """

    def __init__(self, path: Path, key_field: str = "item_id") -> None:
        self.path, self.key_field = path, key_field
        self.records: dict[str, dict[str, Any]] = {}
        if path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            for n, line in enumerate(lines):
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    if n == len(lines) - 1:
                        print(f"{path.name}: dropping truncated last line from an interrupted write")
                        path.write_text("".join(kept + "\n" for kept in lines[:-1]), encoding="utf-8")
                        break
                    raise
                self.records[rec[key_field]] = rec
        path.parent.mkdir(parents=True, exist_ok=True)

    def __contains__(self, key: str) -> bool:
        return key in self.records

    def __len__(self) -> int:
        return len(self.records)

    def add(self, record: dict[str, Any]) -> None:
        key = record[self.key_field]
        if key in self.records:
            raise KeyError(f"duplicate record {key!r} in {self.path}")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
            f.flush()
        self.records[key] = record
