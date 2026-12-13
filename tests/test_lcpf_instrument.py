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
    return {c: {it.item_id: {"pred": p, "correct": p == it.answer_index, "raw": "?" if p is None else "AB"[p]}
                for it, p in zip(its, ps)} for c, ps in preds.items()}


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


def mixed_items() -> list[MCItem]:
    out = []
    for k in range(20):
        bench, task = ("cvbench", "Relation") if k < 10 else ("whatsup", "controlled_a")
        out.append(MCItem(f"m{k}", bench, task, "q", ("left", "right"), k % 2, f"x{k}", {"side": "left"}))
    return out


def test_main_metrics_and_decision():
    from src.lcpf.criteria import decide_main
    from src.lcpf.instrument import main_metrics, task_group

    its = mixed_items()
    truth = [it.answer_index for it in its]
    wrong = [1 - t for t in truth]
    # clean all correct; fisheye breaks items 0..7; LCPF fixes 0..5 and breaks item 19
    fish = wrong[:8] + truth[8:]
    lcpf_good = truth[:6] + wrong[6:8] + truth[8:19] + [wrong[19]]
    runs = runs_from({"A": truth, "B": fish, "C": lcpf_good, "D": fish}, its)
    m = main_metrics(its, runs, "A", "B", ["C", "D"], n_resamples=200)
    assert task_group(its[0]) == "cvbench_relation" and m["n_by_group"] == {"cvbench_relation": 10, "whatsup": 10}
    assert m["fisheye_gap"]["all"]["point"] == pytest.approx(0.4)
    assert m["best_lcpf"] == "C" and m["lcpf_conditions"] == ["C", "D"]
    assert m["recovery"]["all"] == pytest.approx((0.85 - 0.6) / 0.4)
    assert m["recovery"]["whatsup"] is None  # no gap in that group
    assert m["damage_split"] == {"n_damaged_by_fisheye": 8, "best_lcpf_fixes": 0.75, "n_intact": 12,
                                 "best_lcpf_breaks": pytest.approx(1 / 12)}
    assert m["vs_fisheye"]["C"]["n_cond_only_correct"] == 6 and m["vs_fisheye"]["C"]["n_fisheye_only_correct"] == 1
    verdict, reason = decide_main(m)
    assert verdict == "BORDERLINE" and "LoRA" in reason  # recovery 62.5%, but p = 0.125 with 7 discordant pairs

    m["vs_fisheye"]["C"]["mcnemar_p"] = 0.01
    assert decide_main(m)[0] == "STRONG-GO"
    m["recovery"]["all"] = 0.3
    assert decide_main(m)[0] == "GO"
    m["fisheye_gap"]["all"]["point"] = 0.04
    assert decide_main(m)[0] == "NO-GO"
    m["fisheye_gap"]["all"]["point"] = 0.4
    for c in ("C", "D"):
        m["vs_fisheye"][c]["accuracy_diff"]["point"] = 0.005
    verdict, reason = decide_main(m)
    assert verdict == "NO-GO" and "within" in reason


def test_best_by_accuracy_and_paired_comparison():
    from src.lcpf.instrument import best_by_accuracy, paired_comparison

    its = mixed_items()
    truth = [it.answer_index for it in its]
    wrong = [1 - t for t in truth]
    runs = runs_from({"x": wrong[:4] + truth[4:], "y": wrong[:4] + truth[4:], "z": wrong[:10] + truth[10:]}, its)
    assert best_by_accuracy(its, runs, ["x", "y", "z"]) == "x" and best_by_accuracy(its, runs, ["y", "x"]) == "y"
    with pytest.raises(ValueError):
        best_by_accuracy(its, runs, [])
    c = paired_comparison(its, runs, "x", "z", n_resamples=100)
    assert c["accuracy_diff"]["point"] == pytest.approx(0.3) and c["n_x_only_correct"] == 6 and c["n_z_only_correct"] == 0


def test_load_reference_predictions(tmp_path):
    from src.common.io import save_json
    from src.lcpf.runs import load_reference_predictions

    instrument = {"model": "m@r", "min_pixels": 1, "max_pixels": 2, "decoding": "greedy", "fisheye": {"framing": "contain"}}
    conds = {"A": {"pixels": "clean"}, "B": {"pixels": "fisheye"}}
    save_json(tmp_path / "summary.json", {"env": {"gpu": "T4", "dtype": "float16"}, "metrics": {**instrument, "conditions": conds}})
    save_json(tmp_path / "items.json", ["i1", "i2"])
    for name in conds:
        store = JsonlStore(tmp_path / f"preds_{name}.jsonl")
        for i in ("i1", "i2"):
            store.add({"item_id": i, "pred": 0, "correct": True})
    out = load_reference_predictions(tmp_path, ["A", "B"], ["i1", "i2"], conds, instrument, "T4", "float16")
    assert set(out) == {"A", "B"} and set(out["A"]) == {"i1", "i2"}
    bad_cases = [
        (["i1", "i2"], conds, instrument, "L4", "bfloat16"),
        (["i2", "i1"], conds, instrument, "T4", "float16"),
        (["i1", "i2"], {**conds, "B": {"pixels": "rectified"}}, instrument, "T4", "float16"),
        (["i1", "i2"], conds, {**instrument, "max_pixels": 3}, "T4", "float16"),
    ]
    for ids, cs, inst, gpu, dtype in bad_cases:
        with pytest.raises(ValueError, match="cannot reuse"):
            load_reference_predictions(tmp_path, ["A", "B"], ids, cs, inst, gpu, dtype)


def test_main_metrics_requires_conditions():
    from src.lcpf.instrument import main_metrics

    its = mixed_items()
    runs = runs_from({"A": [0] * 20, "B": [0] * 20}, its)
    with pytest.raises(KeyError):
        main_metrics(its, runs, "A", "B", ["C"], n_resamples=50)


def test_lora_metrics_and_decision():
    from src.lcpf.criteria import decide_lora
    from src.lcpf.instrument import lora_metrics

    its = mixed_items()
    truth = [it.answer_index for it in its]
    wrong = [1 - t for t in truth]
    preds = {
        "zeroshot:default": wrong[:10] + truth[10:], "zeroshot:fishrope": wrong[:12] + truth[12:], "zeroshot:lcpf": wrong[:8] + truth[8:],
        "adapted:default": wrong[:8] + truth[8:], "adapted:fishrope": wrong[:8] + truth[8:], "adapted:lcpf": wrong[:1] + truth[1:],
    }
    m = lora_metrics(its, runs_from(preds, its), ["default", "fishrope", "lcpf"], n_resamples=100)
    assert m["accuracy"]["adapted:lcpf"]["all"]["point"] == pytest.approx(0.95)
    assert m["comparisons"]["adapted:lcpf_vs_default"]["accuracy_diff"]["point"] == pytest.approx(0.35)
    assert m["adaptation_gain"]["fishrope"]["accuracy_diff"]["point"] == pytest.approx(0.2)
    assert set(m["comparisons"]) == {f"{ph}:{a}" for ph in ("zeroshot", "adapted")
                                     for a in ("lcpf_vs_default", "lcpf_vs_fishrope", "fishrope_vs_default")}
    verdict, reason = decide_lora(m)
    assert verdict == "GO", reason  # 7 discordant pairs, all for LCPF: p = 0.0156
    m["comparisons"]["adapted:lcpf_vs_fishrope"]["mcnemar_p"] = 0.2
    assert decide_lora(m)[0] == "BORDERLINE"
    m["comparisons"]["adapted:lcpf_vs_default"]["accuracy_diff"]["point"] = 0.01
    assert decide_lora(m)[0] == "NO-GO"
    with pytest.raises(KeyError):
        lora_metrics(its, runs_from({"adapted:lcpf": truth}, its), ["lcpf"], n_resamples=50)


def test_format_stats():
    from src.lcpf.instrument import format_stats

    its = mixed_items()[:4]
    recs = {its[0].item_id: {"raw": "B", "pred": 1}, its[1].item_id: {"raw": " (A). ", "pred": 0},
            its[2].item_id: {"raw": "A mug to the left", "pred": None}, its[3].item_id: {"raw": "The answer is B", "pred": 1}}
    s = format_stats(its, recs)
    assert s == {"n": 4, "unparsable_rate": 0.25, "strict_format_rate": 0.5, "mean_answer_chars": pytest.approx((1 + 4 + 17 + 15) / 4)}
    with pytest.raises(ValueError):
        format_stats([], recs)
