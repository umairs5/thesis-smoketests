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

import http.client
import io
import re
import tarfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator

import numpy as np

from src.common.io import USER_AGENT, load_json, save_json

SDR_BASE_URL = "https://stacks.stanford.edu/file/druid:hq050zr7488/"
# stacks.stanford.edu never answers the default "Python-urllib/x.y" User-Agent (checked
# 2026-12-13: requests hang until timeout); USER_AGENT (src.common.io) is served normally.
PART_NAMES = tuple(f"PASCALRAW.tar.gza{c}" for c in "abcdefghijklmn")
CLASSES = ("person", "car", "bicycle")
ANNOTATION_FRAME = (600, 400)  # (width, height) of the frame the boxes refer to
RAW_SUFFIXES = (".nef",)
ANNOTATIONS_FILE = "annotations.json"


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


Opener = Callable[[str, int, float], tuple[Any, int]]  # (url, offset, timeout) -> (response, part size)
NETWORK_ERRORS = (OSError, http.client.HTTPException)  # timeouts, resets, IncompleteRead, ...


def http_open(url: str, offset: int, timeout: float) -> tuple[Any, int]:
    """Open `url` from byte `offset`; return (response, total size of the part).

    A resumed request must come back as 206 starting exactly at `offset`, else we stop:
    silently restarting from byte 0 would corrupt the gzip stream.
    """
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if offset:
        req.add_header("Range", f"bytes={offset}-")
    resp = urllib.request.urlopen(req, timeout=timeout)
    if not offset:
        return resp, int(resp.headers["Content-Length"])
    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", resp.headers.get("Content-Range", ""))
    if resp.status != 206 or m is None or int(m.group(1)) != offset:
        resp.close()
        raise RuntimeError(f"server did not honour Range from byte {offset} for {url}; cannot resume")
    return resp, int(m.group(3))


class ConcatenatedHTTPStream(io.RawIOBase):
    """Read several URLs back to back as one byte stream.

    Every part must deliver exactly its advertised size. A timeout, reset or early close
    reconnects with an HTTP Range request at the current byte (up to max_retries times in a
    row, exponential backoff), so the consumer sees one uninterrupted, uncorrupted stream.
    """

    def __init__(
        self,
        urls: list[str],
        opener: Opener = http_open,
        max_retries: int = 8,
        timeout: float = 120.0,
        sleep: Callable[[float], None] = time.sleep,
        log: Callable[[str], None] = print,
    ) -> None:
        self.urls = list(urls)
        self.opener, self.max_retries, self.timeout, self.sleep, self.log = opener, max_retries, timeout, sleep, log
        self.part = 0
        self.offset = 0  # bytes read from the current part
        self.size: int | None = None  # advertised size of the current part
        self.total = 0
        self.reconnects = 0
        self.resp: Any = None

    def readable(self) -> bool:
        return True

    def _drop(self) -> None:
        if self.resp is not None:
            try:
                self.resp.close()
            except NETWORK_ERRORS:
                pass
        self.resp = None

    def readinto(self, buffer) -> int:  # type: ignore[override]
        failures = 0
        while self.part < len(self.urls):
            try:
                if self.resp is None:
                    self.resp, size = self.opener(self.urls[self.part], self.offset, self.timeout)
                    if self.size is None:
                        self.size = size
                    elif size != self.size:
                        raise RuntimeError(f"part {self.part} changed size ({self.size} -> {size})")
                n = self.resp.readinto(buffer)
                if n == 0 and self.offset < self.size:  # type: ignore[operator]
                    raise ConnectionError(f"connection closed early at byte {self.offset} of {self.size}")
            except NETWORK_ERRORS as exc:
                self._drop()
                failures += 1
                self.reconnects += 1
                if failures > self.max_retries:
                    raise
                wait = min(2.0**failures, 60.0)
                self.log(
                    f"  network: {type(exc).__name__} on part {self.part + 1} at byte {self.offset}; "
                    f"reconnecting in {wait:.0f}s ({failures}/{self.max_retries})"
                )
                self.sleep(wait)
                continue
            if n:
                self.offset += n
                self.total += n
                if self.offset > self.size:  # type: ignore[operator]
                    raise RuntimeError(f"part {self.part} delivered more than its {self.size} bytes")
                return n
            self._drop()
            self.part, self.offset, self.size = self.part + 1, 0, None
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
    opener: Opener = http_open,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
    log_every_bytes: int = 2**28,
) -> dict[str, list[str]]:
    """Stream the archive once, keeping all annotations and only the selected RAW files.

    Layout: out_dir/annotations.json ({image_id: VOC XML}), out_dir/split.json,
    out_dir/raw/<id>.nef. Annotations go into one file because creating thousands of
    small files on Google Drive is slow enough to stall the HTTP stream.
    Resumable: existing files are kept; the stream stops when nothing is missing.
    Raises if the archive ends before every selected RAW file was found.
    """
    urls = urls or [SDR_BASE_URL + p for p in PART_NAMES]
    raw_dir, split_path, ann_path = out_dir / "raw", out_dir / "split.json", out_dir / ANNOTATIONS_FILE
    params = {"n_calibration": n_calibration, "n_test": n_test, "seed": seed, "max_number": max_number}
    split = _load_split(split_path, params)
    if split is not None and not _missing(split, raw_dir):
        return split
    raw_dir.mkdir(parents=True, exist_ok=True)

    stream = ConcatenatedHTTPStream(urls, opener=opener, sleep=sleep, log=log)
    reader = io.BufferedReader(stream, buffer_size=8 * 2**20)
    missing: set[str] | None = None if split is None else _missing(split, raw_dir)
    xml_texts: dict[str, str] = {}
    seen_dirs: set[str] = set()
    start, next_log = time.time(), log_every_bytes
    state = "reading annotations first" if missing is None else f"resuming, {len(missing)} RAW files missing"
    log(f"streaming PASCAL RAW archive ({state})")
    for tar, member in _members(reader):
        if stream.total >= next_log:
            rate = stream.total / max(time.time() - start, 1e-9) / 2**20
            left = "annotations" if missing is None else f"{len(missing)} RAW files left"
            log(f"  {stream.total / 2**30:.2f} GiB streamed ({rate:.1f} MiB/s, {stream.reconnects} reconnects), {left}")
            next_log += log_every_bytes
        path = PurePosixPath(member.name)
        if not member.isfile() or path.name.startswith("._"):
            continue
        if len(path.parts) > 2 and path.parts[1] not in seen_dirs:  # e.g. PASCALRAW/jpg/...
            seen_dirs.add(path.parts[1])
            log(f"  archive section '{path.parts[1]}/' starts at {stream.total / 2**30:.2f} GiB (first file {path.name})")
        if "annotations" in path.parts:  # the folder also holds .DS_Store and a .git/ directory
            if split is None and path.parent.name == "annotations" and path.suffix == ".xml":
                xml_texts[path.stem] = _read_member(tar, member).decode("utf-8")
            continue
        if split is None:  # first non-annotation file: all annotations have been seen
            if not xml_texts:
                raise RuntimeError("no annotations found before the first image; unexpected archive layout")
            save_json(ann_path, xml_texts)
            split = select_split(load_annotations(out_dir), n_calibration, n_test, seed, max_number)
            save_json(split_path, {"params": params, **split})
            missing = _missing(split, raw_dir)
            log(f"  {len(xml_texts)} annotations saved; split chosen; {len(missing)} RAW files to fetch")
        assert missing is not None
        if path.suffix.lower() in RAW_SUFFIXES and path.stem in missing:
            _write_member(tar, member, raw_dir / (path.stem + ".nef"))
            missing.discard(path.stem)
            if not missing:
                break
    if split is None:
        raise RuntimeError("archive ended before any non-annotation file; unexpected layout")
    left = _missing(split, raw_dir)
    if left:
        raise RuntimeError(f"archive ended with {len(left)} selected RAW files not found, e.g. {sorted(left)[:5]}")
    log(f"done: {stream.total / 2**30:.1f} GiB streamed in {(time.time() - start) / 60:.1f} min, {stream.reconnects} reconnects")
    return split


def load_annotations(out_dir: Path) -> list[VocAnnotation]:
    path = out_dir / ANNOTATIONS_FILE
    if not path.exists():
        raise FileNotFoundError(f"no annotations at {path}; run fetch_subset first")
    texts = load_json(path)
    return [parse_voc(texts[k]) for k in sorted(texts)]


def _load_split(split_path: Path, params: dict) -> dict[str, list[str]] | None:
    if not split_path.exists():
        return None
    saved = load_json(split_path)
    if saved["params"] != params:
        raise ValueError(f"{split_path} was made with {saved['params']}, requested {params}")
    return {"calibration": saved["calibration"], "test": saved["test"]}


def _missing(split: dict[str, list[str]], raw_dir: Path) -> set[str]:
    wanted = set(split["calibration"]) | set(split["test"])
    return {i for i in wanted if not (raw_dir / f"{i}.nef").exists()}


def _read_member(tar: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    src = tar.extractfile(member)
    if src is None:
        raise RuntimeError(f"cannot read {member.name} from archive")
    return src.read()


def _write_member(tar: tarfile.TarFile, member: tarfile.TarInfo, target: Path) -> None:
    src = tar.extractfile(member)
    if src is None:
        raise RuntimeError(f"cannot read {member.name} from archive")
    tmp = target.with_name(target.name + ".part")
    with open(tmp, "wb") as f:
        while chunk := src.read(8 * 2**20):
            f.write(chunk)
    tmp.replace(target)
