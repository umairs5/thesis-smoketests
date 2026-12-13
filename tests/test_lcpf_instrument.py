import numpy as np
import pytest

from src.common.io import JsonlStore
from src.lcpf.criteria import decide_instrument
from src.lcpf.data import MCItem
from src.lcpf.instrument import instrument_metrics, side_flip_rate


def items(n: int = 10) -> list[MCItem]:
    return [MCItem(f"i{k}", "whatsup", "controlled_a", "q", ("A cup to the left of a box", "A cup to the right of a box"),
                   k % 2, f"x{k}.jpg", {"side": "left" if k % 2 == 0 else "right"}) for k in range(n)]


def runs_from(preds: dict[str, list[int | None]], its: list[MCItem]) -> dict:
    return {c: {it.item_id: {"pred": p, "correct": p == it.answer_index} for it, p in zip(its, ps)} for c, ps in preds.items()}


def test_instrument_metrics_and_decision():
    its = items(10)
    truth = [it.answer_index for it in its]
    mirrored = [1 - t for t in truth]
    runs = runs_from({"default": truth, "mirror_w_vit": mirrored[:4] + truth[4:], "mirror_w_llm": [None] + truth[1:]}, its)
    m = instrument_metrics(its, runs, n_resamples=200)
    assert m["accuracy"]["default"]["point"] == 1.0
    assert m["accuracy"]["mirror_w_llm"]["unparsable"] == 1
    assert m["vs_default"]["mirror_w_vit"]["answer_changed_rate"] == pytest.approx(0.4)
    assert m["vs_default"]["mirror_w_vit"]["side_flip_rate"] == pytest.approx(0.4)
    assert m["vs_default"]["mirror_w_llm"]["answer_changed_rate"] == pytest.approx(0.1)  # unparsable counts as changed
    verdict, reason = decide_instrument(m)
    assert verdict == "GO" and "40.0%" in reason

    runs["mirror_w_vit"] = runs_from({"x": [truth[0], 1 - truth[1]] + truth[2:]}, its)["x"]
    verdict, reason = decide_instrument(instrument_metrics(its, runs, n_resamples=200))
    assert verdict == "NO-GO" and "not live" in reason


def test_instrument_metrics_requires_every_item():
    its = items(4)
    runs = runs_from({"default": [0, 1, 0, 1]}, its)
    del runs["default"]["i2"]
    with pytest.raises(KeyError):
        instrument_metrics(its, runs, n_resamples=50)


def test_side_flip_ignores_unparsable():
    its = items(4)
    assert side_flip_rate(its, np.array([0, 1, -1, 0]), np.array([1, 1, 0, -1])) == pytest.approx(0.5)
    assert side_flip_rate(its, np.array([-1] * 4), np.array([0] * 4)) is None


def test_jsonl_store_resume_and_truncated_tail(tmp_path):
    path = tmp_path / "p.jsonl"
    store = JsonlStore(path)
    store.add({"item_id": "a", "pred": 1})
    store.add({"item_id": "b", "pred": None})
    with pytest.raises(KeyError):
        store.add({"item_id": "a", "pred": 2})
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"item_id": "c", "pr')  # crash mid-write
    again = JsonlStore(path)
    assert set(again.records) == {"a", "b"} and again.records["b"]["pred"] is None
    again.add({"item_id": "c", "pred": 0})
    assert len(JsonlStore(path)) == 3
    path.write_text('{"item_id": "a"}\nnot json\n{"item_id": "b"}\n', encoding="utf-8")
    with pytest.raises(Exception):
        JsonlStore(path)  # corruption in the middle is not silently skipped
