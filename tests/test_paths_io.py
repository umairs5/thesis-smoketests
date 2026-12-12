from datetime import datetime, timezone

import numpy as np
import pytest

from src.common.io import cached_json, cached_npz, load_json, save_json
from src.common.paths import SUMMARY_FILE, config_hash, make_timestamp, resolve_run_dir

T0 = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
T1 = datetime(2026, 1, 2, 4, 0, 0, tzinfo=timezone.utc)


def test_timestamp_format_sorts_in_time_order():
    assert make_timestamp(T0) == "20260102T030405Z"
    assert make_timestamp(T0) < make_timestamp(T1)


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_new_run_then_resume_then_new_after_finish(tmp_path):
    cfg = {"seed": 0, "bits": 4}
    run, resumed = resolve_run_dir("exp", cfg, root=tmp_path, now=T0)
    assert not resumed and run == tmp_path / "exp" / "20260102T030405Z"
    assert load_json(run / "config.json") == cfg

    again, resumed = resolve_run_dir("exp", cfg, root=tmp_path, now=T1)
    assert resumed and again == run

    (run / SUMMARY_FILE).write_text("{}")
    fresh, resumed = resolve_run_dir("exp", cfg, root=tmp_path, now=T1)
    assert not resumed and fresh.name == "20260102T040000Z"


def test_different_config_does_not_resume(tmp_path):
    run_a, _ = resolve_run_dir("exp", {"bits": 4}, root=tmp_path, now=T0)
    run_b, resumed = resolve_run_dir("exp", {"bits": 6}, root=tmp_path, now=T1)
    assert not resumed and run_b != run_a


def test_cached_json_computes_once(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"x": 1}

    path = tmp_path / "sub" / "c.json"
    assert cached_json(path, compute) == {"x": 1}
    assert cached_json(path, compute) == {"x": 1}
    assert len(calls) == 1
    assert not list(path.parent.glob("*.tmp"))


def test_cached_npz_roundtrip_and_computes_once(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"a": np.arange(4), "b": np.eye(2)}

    path = tmp_path / "c.npz"
    first = cached_npz(path, compute)
    second = cached_npz(path, compute)
    assert len(calls) == 1
    np.testing.assert_array_equal(first["b"], second["b"])


def test_save_json_overwrites_atomically(tmp_path):
    path = tmp_path / "x.json"
    save_json(path, {"v": 1})
    save_json(path, {"v": 2})
    assert load_json(path) == {"v": 2}


def test_npz_requires_suffix(tmp_path):
    with pytest.raises(ValueError):
        cached_npz(tmp_path / "x.bin", lambda: {"a": np.zeros(1)})
