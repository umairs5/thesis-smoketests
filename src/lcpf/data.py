"""D2 benchmarks as multiple-choice items, the fixed prompt, the answer parser, image caching.

CV-Bench (nyu-visionx/CV-Bench, config "2D", split "test"): 2D Relation + Count.
What'sUp (Kamath et al., EMNLP 2023; github.com/amitakamath/whatsup_vlms): left/right items
from Controlled_Images_A, Controlled_Images_B and COCO_QA_two_obj, fetched from the official
Google Drive IDs used by the authors' loader (dataset_zoo/aro_datasets.py) and, for COCO
images, from images.cocodataset.org. In What'sUp the first caption is always the correct one,
so options are shuffled per item with a fixed seed.
"""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import numpy as np

from src.common.io import download_file

LETTERS = "ABCDEFGHIJ"
PROMPT_TEMPLATE = "{question}\n{options}\nAnswer with the option's letter from the given choices directly."

CVBENCH_REPO = "nyu-visionx/CV-Bench"
CVBENCH_REVISION = "bc284db50d036958861cb60cdd7b77612052ce0d"  # checked 2026-12-13
CVBENCH_TASKS = ("Relation", "Count")

WHATSUP_FILES = {  # name -> (Google Drive file id, kind); from the authors' official loader
    "controlled_a.json": ("1ap8mmmpQjLIjPGuplkpBgc1hoEHCj4hm", "json"),
    "controlled_b.json": ("1unNNosLbdy9NDjgj4l8fsQP3WiAAGA6z", "json"),
    "coco_qa_two_obj.json": ("1TCEoM0mgFmz8T4cF7PQ3XJmO6JjtiQ-s", "json"),
    "controlled_images.tar.gz": ("19KGYVQjrV3syb00GgcavB2nZTW5NXX0H", "tar"),
    "controlled_clevr.tar.gz": ("13jdBpg8t3NqW3jrL6FK8HO93vwsUjDxG", "tar"),
}
COCO_VAL2017_URL = "http://images.cocodataset.org/val2017/{image_id:012d}.jpg"
COCO_TRAIN2017_URL = "http://images.cocodataset.org/train2017/{image_id:012d}.jpg"
COCO_ANNOTATIONS_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


@dataclass(frozen=True)
class MCItem:
    item_id: str
    benchmark: str  # "cvbench" | "whatsup"
    task: str  # e.g. "Relation", "Count", "controlled_a", "coco_two_obj"
    question: str
    choices: tuple[str, ...]
    answer_index: int
    image_ref: str  # CV-Bench row idx, or image path relative to the What'sUp root
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 2 <= len(self.choices) <= len(LETTERS):
            raise ValueError(f"{self.item_id}: {len(self.choices)} choices")
        if not 0 <= self.answer_index < len(self.choices):
            raise ValueError(f"{self.item_id}: answer index {self.answer_index} out of range")


def format_prompt(item: MCItem) -> str:
    options = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(item.choices))
    return PROMPT_TEMPLATE.format(question=item.question, options=options)


# "A" is also an English article ("A mug to the left..."), so a bare leading letter only
# counts when it stands alone or is followed by punctuation, never by a word.
_DECOR = r"[\s*\"'`]*"
_LEADING = re.compile(rf"^{_DECOR}(?:\(([A-J])\)|([A-J])(?={_DECOR}$|[.,:;)\]]))")
_ANSWER_IS = re.compile(r"(?:answer|option)\s*(?:is|:)?\s*\(?([A-J])\)?(?![A-Za-z])", re.IGNORECASE)
_PARENTHESISED = re.compile(r"\(([A-J])\)")


def parse_letter(text: str, n_choices: int) -> int | None:
    """Extract the chosen option index from a model answer, or None if unparsable.

    Accepted, in order: a leading letter ("B", "(B)", "B.", "B) cat", "**B**", or a lone
    lowercase "b"); "answer is B" / "Answer: (B)" / "Option B"; exactly one distinct
    parenthesised letter anywhere ("I think (C)"). Letters beyond n_choices are invalid.
    """
    valid = LETTERS[:n_choices]
    s = text.strip()
    found = {g for g in _PARENTHESISED.findall(s) if g in valid}
    if len(found) > 1:
        return None  # "(A) or (B)" is ambiguous
    lone = s.strip(" .()*\"'`")
    if len(lone) == 1 and lone.upper() in valid:
        return valid.index(lone.upper())
    m = _LEADING.search(s)
    if m:
        letter = m.group(1) or m.group(2)
        return valid.index(letter) if letter in valid else None
    m = _ANSWER_IS.search(s)
    if m and m.group(1).upper() in valid:
        return valid.index(m.group(1).upper())
    return valid.index(found.pop()) if len(found) == 1 else None


def score(item: MCItem, prediction: int | None) -> bool:
    """Unparsable (None) counts as wrong."""
    return prediction is not None and prediction == item.answer_index


# ---------------------------------------------------------------- CV-Bench


def cvbench_item(row: dict[str, Any]) -> MCItem:
    """Convert one CV-Bench row (dataset schema as of CVBENCH_REVISION)."""
    m = re.fullmatch(r"\(([A-J])\)", str(row["answer"]).strip())
    if m is None:
        raise ValueError(f"CV-Bench idx {row['idx']}: unexpected answer {row['answer']!r}")
    return MCItem(
        item_id=f"cvbench_{row['idx']}",
        benchmark="cvbench",
        task=str(row["task"]),
        question=str(row["question"]),
        choices=tuple(str(c) for c in row["choices"]),
        answer_index=LETTERS.index(m.group(1)),
        image_ref=str(row["idx"]),
        meta={"source": row.get("source"), "bbox": row.get("bbox"), "filename": row.get("filename"),
              "source_filename": row.get("source_filename")},
    )


def select_balanced(
    items: list[MCItem], key: Callable[[MCItem], str], per_group: int, seed: int
) -> list[MCItem]:
    """Seeded sample of `per_group` items from each group; raises if a group is too small."""
    groups: dict[str, list[MCItem]] = {}
    for it in sorted(items, key=lambda i: i.item_id):
        groups.setdefault(key(it), []).append(it)
    rng = np.random.default_rng(seed)
    chosen: list[MCItem] = []
    for name in sorted(groups):
        pool = groups[name]
        if len(pool) < per_group:
            raise ValueError(f"group {name!r} has {len(pool)} items, need {per_group}")
        chosen.extend(pool[i] for i in sorted(rng.choice(len(pool), per_group, replace=False)))
    return chosen


def select_disjoint(
    items: list[MCItem], exclude: set[str], key: Callable[[MCItem], str], per_group_max: int, seed: int
) -> list[MCItem]:
    """Balanced seeded sample from the items not in `exclude` (e.g. a dev split beside a test split).

    Per group: min(per_group_max, size of the smallest remaining group). Raises if a group is empty.
    """
    pool = [i for i in items if i.item_id not in exclude]
    sizes: dict[str, int] = {}
    for it in pool:
        sizes[key(it)] = sizes.get(key(it), 0) + 1
    if not sizes or min(sizes.values()) == 0:
        raise ValueError("no items left after excluding the test split")
    return select_balanced(pool, key, min(per_group_max, min(sizes.values())), seed)


def select_cvbench(items: list[MCItem], n_total: int = 600, seed: int = 0) -> list[MCItem]:
    """Balanced over CVBENCH_TASKS (n_total / 2 each)."""
    wanted = [i for i in items if i.task in CVBENCH_TASKS]
    if n_total % len(CVBENCH_TASKS):
        raise ValueError(f"n_total must be divisible by {len(CVBENCH_TASKS)}")
    return select_balanced(wanted, lambda i: i.task, n_total // len(CVBENCH_TASKS), seed)


def load_cvbench_items() -> tuple[list[MCItem], Any]:
    """Download (HF cache) CV-Bench 2D at the pinned revision. Returns (items, hf_dataset)."""
    from datasets import load_dataset

    ds = load_dataset(CVBENCH_REPO, "2D", split="test", revision=CVBENCH_REVISION)
    rows = ds.remove_columns(["image"])
    return [cvbench_item(r) for r in rows], ds


# ---------------------------------------------------------------- What'sUp

WHATSUP_QUESTION = "Which caption correctly describes the image?"


def relation_side(caption: str) -> str | None:
    c = f" {caption.lower()} "
    if " left " in c:
        return "left"
    if " right " in c:
        return "right"
    return None


def _shuffled(correct: str, others: list[str], item_id: str, seed: int) -> tuple[tuple[str, ...], int]:
    options = [correct, *others]
    digest = int(hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()[:16], 16)
    order = np.random.default_rng(digest).permutation(len(options))
    shuffled = tuple(options[i] for i in order)
    return shuffled, int(np.where(order == 0)[0][0])


def whatsup_controlled_items(entries: list[dict[str, Any]], subset: str, seed: int = 0) -> list[MCItem]:
    """Controlled_Images_A/B entries: {'image_path', 'caption_options'} with option 0 correct."""
    items = []
    for e in entries:
        caps = list(e["caption_options"])
        side = relation_side(caps[0])
        if side is None:
            continue
        item_id = f"whatsup_{subset}_{PurePosixPath(e['image_path']).stem}"
        choices, answer = _shuffled(caps[0], caps[1:], item_id, seed)
        rel_path = str(PurePosixPath(e["image_path"]).relative_to("data"))
        items.append(MCItem(item_id, "whatsup", subset, WHATSUP_QUESTION, choices, answer, rel_path, {"side": side}))
    return items


def whatsup_coco_items(entries: list[list[Any]], seed: int = 0) -> list[MCItem]:
    """COCO_QA_two_obj entries: [image_id, correct caption, wrong caption]."""
    items = []
    for n, (image_id, correct, *wrong) in enumerate(entries):
        side = relation_side(correct)
        if side is None:
            continue
        item_id = f"whatsup_coco_two_obj_{n}_{image_id}"
        choices, answer = _shuffled(correct, list(wrong), item_id, seed)
        items.append(
            MCItem(item_id, "whatsup", "coco_two_obj", WHATSUP_QUESTION, choices, answer,
                   f"coco_val2017/{int(image_id):012d}.jpg", {"side": side, "coco_id": int(image_id)})
        )
    return items


def select_whatsup(items: list[MCItem], n_total: int = 600, seed: int = 0) -> list[MCItem]:
    """Balanced over the correct relation (left vs right), n_total / 2 each."""
    return select_balanced(items, lambda i: i.meta["side"], n_total // 2, seed)


def fetch_whatsup(root: Path) -> None:
    """Download the What'sUp JSONs and controlled image tarballs (official Drive IDs). Idempotent."""
    import gdown

    root.mkdir(parents=True, exist_ok=True)
    for name, (file_id, kind) in WHATSUP_FILES.items():
        target = root / name
        if not target.exists():
            if gdown.download(id=file_id, output=str(target), quiet=True) is None:
                raise RuntimeError(f"gdown failed for {name} ({file_id})")
        if kind == "tar":
            marker = root / f".{name}.extracted"
            if not marker.exists():
                with tarfile.open(target) as tar:
                    tar.extractall(root, filter="data")
                marker.touch()


def load_whatsup_items(root: Path, seed: int = 0) -> list[MCItem]:
    def read(name: str) -> Any:
        return json.loads((root / name).read_text(encoding="utf-8"))

    return (
        whatsup_controlled_items(read("controlled_a.json"), "controlled_a", seed)
        + whatsup_controlled_items(read("controlled_b.json"), "controlled_b", seed)
        + whatsup_coco_items(read("coco_qa_two_obj.json"), seed)
    )


def fetch_coco_images(root: Path, items: list[MCItem]) -> None:
    """Download the COCO val2017 images used by the selected What'sUp items."""
    for it in items:
        if "coco_id" not in it.meta:
            continue
        target = root / it.image_ref
        if not target.exists():
            download_file(COCO_VAL2017_URL.format(image_id=it.meta["coco_id"]), target)


# ---------------------------------------------------------------- COCO captions (LoRA probe training data)


@dataclass(frozen=True)
class CaptionSample:
    image_id: int  # COCO train2017 (disjoint from the val2017 images used by What'sUp)
    caption: str


def fetch_coco_train_captions(root: Path) -> Path:
    """captions_train2017.json from the official annotations zip (downloaded once). Returns its path."""
    target = root / "captions_train2017.json"
    if target.exists():
        return target
    zip_path = root / "annotations_trainval2017.zip"
    if not zip_path.exists():
        download_file(COCO_ANNOTATIONS_ZIP, zip_path, timeout=600.0)
    with zipfile.ZipFile(zip_path) as zf:
        data = zf.read("annotations/captions_train2017.json")
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(target)
    return target


_COCO_SOURCE = re.compile(r"/coco/(train|val)2017/(\d+)\.jpg$")


def benchmark_coco_ids(items: list[MCItem]) -> dict[int, str]:
    """COCO image id -> split ("train" / "val") for every benchmark item built on a COCO image.

    CV-Bench rows name their source as source_filename "/coco/val2017/<id>.jpg"; What'sUp COCO items
    are val2017. Raises if a COCO-sourced CV-Bench row has no parsable source_filename.
    """
    out: dict[int, str] = {}
    for it in items:
        if it.benchmark == "cvbench" and it.meta.get("source") == "COCO":
            m = _COCO_SOURCE.search(str(it.meta.get("source_filename") or ""))
            if m is None:
                raise ValueError(f"{it.item_id}: COCO source without a parsable source_filename {it.meta.get('source_filename')!r}")
            out[int(m.group(2))] = m.group(1)
        elif "coco_id" in it.meta:
            out[int(it.meta["coco_id"])] = "val"
    return out


def select_caption_samples(
    captions: dict[str, Any], n: int, seed: int, exclude_ids: frozenset[int] | set[int] = frozenset()
) -> list[CaptionSample]:
    """n distinct images and one caption each, both seeded, from a COCO captions JSON.

    exclude_ids: image ids that must not be used (e.g. benchmark images), removed before sampling.
    """
    by_image: dict[int, list[str]] = {}
    for ann in captions["annotations"]:
        by_image.setdefault(int(ann["image_id"]), []).append(str(ann["caption"]).strip())
    ids = sorted(i for i in by_image if i not in exclude_ids)
    if len(ids) < n:
        raise ValueError(f"only {len(ids)} captioned images, need {n}")
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.choice(len(ids), n, replace=False):
        caps = sorted(by_image[ids[i]])
        out.append(CaptionSample(ids[i], caps[int(rng.integers(len(caps)))]))
    return out


def fetch_coco_train_images(root: Path, image_ids: list[int], workers: int = 16) -> None:
    """Download the given COCO train2017 images (parallel; any failure raises)."""
    todo = [i for i in image_ids if not (root / f"{i:012d}.jpg").exists()]

    def fetch(image_id: int) -> None:
        download_file(COCO_TRAIN2017_URL.format(image_id=image_id), root / f"{image_id:012d}.jpg")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, todo))


# ---------------------------------------------------------------- image cache


def cached_image(path: Path, make: Callable[[], np.ndarray]) -> np.ndarray:
    """Load an RGB uint8 PNG from `path`, or make it, save it and return it."""
    from PIL import Image

    if path.exists():
        return np.asarray(Image.open(path).convert("RGB"))
    img = make()
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected an RGB uint8 image, got {img.dtype} {img.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    Image.fromarray(img).save(tmp)
    tmp.replace(path)
    return img
