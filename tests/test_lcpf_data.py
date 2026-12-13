import numpy as np
import pytest

from src.lcpf.data import (
    MCItem,
    cached_image,
    cvbench_item,
    format_prompt,
    parse_letter,
    score,
    select_cvbench,
    select_whatsup,
    whatsup_coco_items,
    whatsup_controlled_items,
)

# Real CV-Bench row structure (datasets-server, revision bc284db5).
CVB_ROW = {
    "idx": 1, "type": "2D", "task": "Count", "question": "How many cushions are in the image?",
    "choices": ["4", "5", "8", "0", "6", "7"], "answer": "(E)", "filename": "img/2D/count/ade20k_100.png",
    "source": "ADE20K", "bbox": None,
}


@pytest.mark.parametrize(
    "text,n,expected",
    [
        ("B", 4, 1), ("(B)", 4, 1), ("B.", 4, 1), ("B) cat", 4, 1), ("**C**", 4, 2), (" d ", 4, 3),
        ("The answer is C", 4, 2), ("Answer: (D)", 4, 3), ("Option A", 4, 0), ("I think (C) fits", 4, 2),
        ("A mug to the left of a knife", 4, None),  # caption text, not the option letter
        ("A", 4, 0), ("(A) or (B)", 4, None), ("E", 4, None), ("F", 6, 5), ("", 4, None), ("none", 4, None),
    ],
)
def test_parse_letter(text, n, expected):
    assert parse_letter(text, n) == expected


def test_cvbench_item_and_prompt():
    it = cvbench_item(CVB_ROW)
    assert it.item_id == "cvbench_1" and it.task == "Count" and it.answer_index == 4
    prompt = format_prompt(it)
    assert prompt.startswith("How many cushions") and "(E) 6" in prompt and "(F) 7" in prompt
    assert prompt.endswith("Answer with the option's letter from the given choices directly.")
    assert score(it, 4) and not score(it, 0) and not score(it, None)
    with pytest.raises(ValueError):
        cvbench_item({**CVB_ROW, "answer": "E"})


def items(task: str, n: int) -> list[MCItem]:
    return [MCItem(f"{task}_{i}", "cvbench", task, "q", ("a", "b"), 0, str(i)) for i in range(n)]


def test_select_cvbench_balanced_and_deterministic():
    pool = items("Relation", 650) + items("Count", 788) + items("Depth", 600)
    sel = select_cvbench(pool, 600, seed=0)
    assert len(sel) == 600 and sum(i.task == "Count" for i in sel) == 300
    assert not any(i.task == "Depth" for i in sel)
    assert [i.item_id for i in sel] == [i.item_id for i in select_cvbench(pool[::-1], 600, seed=0)]
    assert sel != select_cvbench(pool, 600, seed=1)
    with pytest.raises(ValueError):
        select_cvbench(items("Relation", 10) + items("Count", 10), 600)


def test_whatsup_items_shuffle_options_and_keep_answer():
    controlled = [
        {"image_path": f"data/controlled_images/mug_{rel}_knife{n}.jpeg",
         "caption_options": [f"A mug {txt} a knife", "A mug on a knife", "A mug under a knife", "A mug behind a knife"]}
        for n in range(20) for rel, txt in [("left", "to the left of"), ("right", "to the right of"), ("on", "on")]
    ]
    its = whatsup_controlled_items(controlled, "controlled_a", seed=0)
    assert len(its) == 40  # "on" items are not left/right
    assert all(it.choices[it.answer_index].startswith(("A mug to the left", "A mug to the right")) for it in its)
    assert len({it.answer_index for it in its}) > 1  # correct option is not always A
    assert its[0].image_ref.startswith("controlled_images/")
    assert [i.choices for i in its] == [i.choices for i in whatsup_controlled_items(controlled, "controlled_a", 0)]

    coco = [[37777, "A photo of a dining table to the left of a refrigerator",
             "A photo of a dining table to the right of a refrigerator"], [5, "A dog above a cat", "A dog below a cat"]]
    c_items = whatsup_coco_items(coco)
    assert len(c_items) == 1 and c_items[0].meta == {"side": "left", "coco_id": 37777}
    assert c_items[0].image_ref == "coco_val2017/000000037777.jpg"

    sel = select_whatsup(its, n_total=20, seed=0)
    assert sum(i.meta["side"] == "left" for i in sel) == 10


def test_cached_image_roundtrip(tmp_path):
    calls = []
    img = np.random.default_rng(0).integers(0, 256, (8, 10, 3), dtype=np.uint8)

    def make():
        calls.append(1)
        return img

    p = tmp_path / "c" / "x.png"
    np.testing.assert_array_equal(cached_image(p, make), img)
    np.testing.assert_array_equal(cached_image(p, make), img)
    assert len(calls) == 1
    with pytest.raises(ValueError):
        cached_image(tmp_path / "bad.png", lambda: np.zeros((4, 4), np.float32))


def test_select_disjoint_balances_the_remainder():
    from src.lcpf.data import select_disjoint

    pool = items("Relation", 10) + items("Count", 6)
    exclude = {f"Count_{i}" for i in range(4)} | {"Relation_0"}
    sel = select_disjoint(pool, exclude, lambda i: i.task, per_group_max=5, seed=0)
    assert sum(i.task == "Count" for i in sel) == 2 and sum(i.task == "Relation" for i in sel) == 2  # min remaining = 2
    assert not exclude & {i.item_id for i in sel}
    assert len(select_disjoint(pool, set(), lambda i: i.task, per_group_max=3, seed=0)) == 6
    with pytest.raises(ValueError):
        select_disjoint(pool, {i.item_id for i in pool}, lambda i: i.task, 5, 0)


def test_select_caption_samples_and_coco_fetchers(tmp_path, monkeypatch):
    import json
    import zipfile

    import src.lcpf.data as data

    captions = {"annotations": [{"image_id": i, "caption": f" cap {i}-{j} "} for i in range(10) for j in range(3)]}
    a = data.select_caption_samples(captions, 4, seed=0)
    assert a == data.select_caption_samples(captions, 4, seed=0) and a != data.select_caption_samples(captions, 4, seed=1)
    assert len({s.image_id for s in a}) == 4 and all(s.caption.startswith(f"cap {s.image_id}-") for s in a)
    with pytest.raises(ValueError):
        data.select_caption_samples(captions, 11, seed=0)

    calls = []

    def fake_download(url, target, timeout=120.0):
        calls.append(url)
        target.parent.mkdir(parents=True, exist_ok=True)
        if url.endswith(".zip"):
            with zipfile.ZipFile(target, "w") as zf:
                zf.writestr("annotations/captions_train2017.json", json.dumps(captions))
        else:
            target.write_bytes(b"jpg")

    monkeypatch.setattr(data, "download_file", fake_download)
    path = data.fetch_coco_train_captions(tmp_path / "coco")
    assert json.loads(path.read_text()) == captions and data.fetch_coco_train_captions(tmp_path / "coco") == path
    data.fetch_coco_train_images(tmp_path / "coco" / "images", [3, 7], workers=2)
    data.fetch_coco_train_images(tmp_path / "coco" / "images", [3, 7], workers=2)  # cached: no new downloads
    assert sorted(calls[1:]) == [data.COCO_TRAIN2017_URL.format(image_id=i) for i in (3, 7)]

    def failing(url, target, timeout=120.0):
        raise OSError("network down")

    monkeypatch.setattr(data, "download_file", failing)
    with pytest.raises(OSError):
        data.fetch_coco_train_images(tmp_path / "coco" / "images", [9], workers=2)


def test_benchmark_coco_ids_and_caption_exclusion():
    from src.lcpf.data import MCItem, benchmark_coco_ids, select_caption_samples

    def cvb(i: int, source: str, path):
        return MCItem(f"cvbench_{i}", "cvbench", "Count", "q", ("a", "b"), 0, str(i), {"source": source, "source_filename": path})

    items = [cvb(0, "COCO", "/coco/val2017/000000346232.jpg"), cvb(1, "ADE20K", None), cvb(2, "COCO", "/coco/train2017/000000000009.jpg"),
             MCItem("whatsup_coco_two_obj_0_77", "whatsup", "coco_two_obj", "q", ("a", "b"), 0, "x", {"side": "left", "coco_id": 77})]
    assert benchmark_coco_ids(items) == {346232: "val", 9: "train", 77: "val"}
    with pytest.raises(ValueError):
        benchmark_coco_ids([cvb(3, "COCO", "img/2D/count/coco_1.png")])
    captions = {"annotations": [{"image_id": i, "caption": f"c{i}"} for i in range(12)]}
    picked = select_caption_samples(captions, 10, seed=0, exclude_ids={9, 3})
    assert {s.image_id for s in picked} == set(range(12)) - {9, 3}
    with pytest.raises(ValueError):
        select_caption_samples(captions, 11, seed=0, exclude_ids={9, 3})
