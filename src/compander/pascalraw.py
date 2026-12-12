"""PASCAL RAW (Omid-Zohoor, Ta, Murmann): annotations, seeded split, streaming subset fetch.

Official source: Stanford Digital Repository, https://purl.stanford.edu/hq050zr7488
(CC BY-NC-SA 3.0). The only full-resolution distribution is one ~148 GB .tar.gz split
into 14 parts (PASCALRAW.tar.gzaa ... gzan). The archive is ordered annotations/ ->
jpg/ -> RAW files, so a subset can be streamed: read all annotations, pick the split,
extract only the selected NEFs, and stop as soon as all of them are on disk.

Facts checked against the archive (2026-12-13):
- annotations are VOC XML with boxes in the 600x400 (10x downscaled) frame;
- no official train/test split ships in the annotations, and the code repositories
  named in the README (bitbucket.org/pascalraw/*) return HTTP 410. The split here is
  therefore a fixed-seed disjoint random selection.
"""

from __future__ import annotations

import io
import json
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator

import numpy as np

SDR_BASE_URL = "https://stacks.stanford.edu/file/druid:hq050zr7488/"
PART_NAMES = tuple(f"PASCALRAW.tar.gza{c}" for c in "abcdefghijklmn")
CLASSES = ("person", "car", "bicycle")
ANNOTATION_FRAME = (600, 400)  # (width, height) of the frame the boxes refer to
RAW_SUFFIXES = (".nef",)


@dataclass(frozen=True)
class VocObject:
    name: str
    box: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax in the annotation frame
    difficult: bool


@dataclass(frozen=True)
class VocAnnotation:
    image_id: str
    width: int
    height: int
    objects: tuple[VocObject, ...]


def parse_voc(xml_text: str) -> VocAnnotation:
    root = ET.fromstring(xml_text)
    image_id = PurePosixPath(_text(root, "filename")).stem
    size = root.find("size")
    if size is None:
        raise ValueError(f"{image_id}: missing <size>")
    objects = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        if bb is None:
            raise ValueError(f"{image_id}: object without <bndbox>")
        box = tuple(float(_text(bb, k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        difficult = obj.find("difficult")
        objects.append(
            VocObject(_text(obj, "name"), box, difficult is not None and difficult.text == "1")  # type: ignore[arg-type]
        )
    return VocAnnotation(image_id, int(_text(size, "width")), int(_text(size, "height")), tuple(objects))


def _text(node: ET.Element, tag: str) -> str:
    child = node.find(tag)
    if child is None or child.text is None:
        raise ValueError(f"missing <{tag}>")
    return child.text.strip()


def image_number(image_id: str) -> int:
    """'2014_000123' -> 123."""
    return int(image_id.rsplit("_", 1)[1])


def select_split(
    annotations: list[VocAnnotation],
    n_calibration: int,
    n_test: int,
    seed: int,
    max_number: int | None = None,
) -> dict[str, list[str]]:
    """Disjoint seeded random calibration/test split over images containing ≥1 CLASSES object."""
    pool = sorted(
        a.image_id
        for a in annotations
        if any(o.name in CLASSES for o in a.objects)
        and (max_number is None or image_number(a.image_id) <= max_number)
    )
    need = n_calibration + n_test
    if len(pool) < need:
        raise ValueError(f"only {len(pool)} eligible images, need {need}")
    order = np.random.default_rng(seed).permutation(len(pool))
    chosen = [pool[i] for i in order[:need]]
    return {"calibration": sorted(chosen[:n_calibration]), "test": sorted(chosen[n_calibration:])}


class ConcatenatedHTTPStream(io.RawIOBase):
    """Read several URLs back to back as one stream; resumes a part with HTTP Range on errors."""

    def __init__(self, urls: list[str], max_retries: int = 5, timeout: float = 60.0) -> None:
        self.urls = list(urls)
        self.max_retries = max_retries
        self.timeout = timeout
        self.part = 0
        self.offset = 0  # bytes read from the current part
        self.total = 0
        self.resp = None

    def readable(self) -> bool:
        return True

    def _open(self) -> None:
        req = urllib.request.Request(self.urls[self.part])
        if self.offset:
            req.add_header("Range", f"bytes={self.offset}-")
        self.resp = urllib.request.urlopen(req, timeout=self.timeout)
        if self.offset and getattr(self.resp, "status", None) != 206:
            raise RuntimeError(f"server ignored Range request for {self.urls[self.part]}; cannot resume")

    def readinto(self, buffer) -> int:  # type: ignore[override]
        retries = 0
        while self.part < len(self.urls):
            try:
                if self.resp is None:
                    self._open()
                n = self.resp.readinto(buffer)  # type: ignore[union-attr]
            except OSError:
                if self.resp is not None:
                    self.resp.close()
                self.resp = None
                retries += 1
                if retries > self.max_retries:
                    raise
                time.sleep(2**retries)
                continue
            if n:
                self.offset += n
                self.total += n
                return n
            self.resp.close()  # type: ignore[union-attr]
            self.resp = None
            self.part += 1
            self.offset = 0
        return 0


def _members(stream: io.BufferedReader) -> Iterator[tuple[tarfile.TarFile, tarfile.TarInfo]]:
    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            yield tar, member


def fetch_subset(
    out_dir: Path,
    n_calibration: int = 300,
    n_test: int = 300,
    seed: int = 0,
    max_number: int | None = None,
    urls: list[str] | None = None,
    log_every_bytes: int = 2**30,
) -> dict[str, list[str]]:
    """Stream the archive once, keeping all annotations and only the selected RAW files.

    Layout: out_dir/annotations/*.xml, out_dir/split.json, out_dir/raw/<id>.nef.
    Resumable: existing files are kept; the stream stops when nothing is missing.
    Raises if the archive ends before every selected RAW file was found.
    """
    urls = urls or [SDR_BASE_URL + p for p in PART_NAMES]
    ann_dir, raw_dir, split_path = out_dir / "annotations", out_dir / "raw", out_dir / "split.json"
    params = {"n_calibration": n_calibration, "n_test": n_test, "seed": seed, "max_number": max_number}
    split = _load_split(split_path, params)
    if split is not None and not _missing(split, raw_dir):
        return split
    ann_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    stream = ConcatenatedHTTPStream(urls)
    reader = io.BufferedReader(stream, buffer_size=8 * 2**20)
    missing: set[str] | None = None if split is None else _missing(split, raw_dir)
    start, next_log = time.time(), log_every_bytes
    for tar, member in _members(reader):
        path = PurePosixPath(member.name)
        if not member.isfile() or path.name.startswith("._"):
            continue
        if path.parent.name == "annotations" and path.suffix == ".xml":
            target = ann_dir / path.name
            if not target.exists():
                _write_member(tar, member, target)
            continue
        if split is None:  # first non-annotation file: all annotations have been seen
            split = select_split(load_annotations(ann_dir), n_calibration, n_test, seed, max_number)
            split_path.write_text(json.dumps({"params": params, **split}, indent=2), encoding="utf-8")
            missing = _missing(split, raw_dir)
        assert missing is not None
        if path.suffix.lower() in RAW_SUFFIXES and path.stem in missing:
            _write_member(tar, member, raw_dir / (path.stem + ".nef"))
            missing.discard(path.stem)
            if not missing:
                break
        if stream.total >= next_log:
            rate = stream.total / (time.time() - start) / 2**20
            print(f"streamed {stream.total / 2**30:.1f} GiB ({rate:.0f} MiB/s), {len(missing)} RAW files left")
            next_log += log_every_bytes
    if split is None:
        raise RuntimeError("archive ended before any non-annotation file; unexpected layout")
    left = _missing(split, raw_dir)
    if left:
        raise RuntimeError(f"archive ended with {len(left)} selected RAW files not found, e.g. {sorted(left)[:5]}")
    return split


def load_annotations(ann_dir: Path) -> list[VocAnnotation]:
    files = sorted(ann_dir.glob("*.xml"))
    if not files:
        raise FileNotFoundError(f"no annotations in {ann_dir}")
    return [parse_voc(f.read_text(encoding="utf-8")) for f in files]


def _load_split(split_path: Path, params: dict) -> dict[str, list[str]] | None:
    if not split_path.exists():
        return None
    saved = json.loads(split_path.read_text(encoding="utf-8"))
    if saved["params"] != params:
        raise ValueError(f"{split_path} was made with {saved['params']}, requested {params}")
    return {"calibration": saved["calibration"], "test": saved["test"]}


def _missing(split: dict[str, list[str]], raw_dir: Path) -> set[str]:
    wanted = set(split["calibration"]) | set(split["test"])
    return {i for i in wanted if not (raw_dir / f"{i}.nef").exists()}


def _write_member(tar: tarfile.TarFile, member: tarfile.TarInfo, target: Path) -> None:
    src = tar.extractfile(member)
    if src is None:
        raise RuntimeError(f"cannot read {member.name} from archive")
    tmp = target.with_name(target.name + ".part")
    with open(tmp, "wb") as f:
        while chunk := src.read(8 * 2**20):
            f.write(chunk)
    tmp.replace(target)
