import io
import json
import tarfile
import threading
import time

import numpy as np
import pytest

from src.compander.pascalraw import (
    PART_NAMES,
    ParallelRangeStream,
    fetch_subset,
    image_number,
    load_annotations,
    parse_voc,
    select_split,
)

# Same structure as the real archive's annotations (checked 2026-12-13).
XML = """<annotation>
  <folder>VOC2014</folder><filename>{id}.png</filename>
  <object><name>{cls}</name>
    <bndbox><xmax>592</xmax><xmin>183</xmin><ymax>338</ymax><ymin>1</ymin></bndbox>
    <difficult>0</difficult></object>
  <size><depth>1</depth><height>400</height><width>600</width></size>
</annotation>"""


def ids(n: int) -> list[str]:
    return [f"2014_{i:06d}" for i in range(1, n + 1)]


def test_parse_voc():
    ann = parse_voc(XML.format(id="2014_000001", cls="car"))
    assert ann.image_id == "2014_000001" and (ann.width, ann.height) == (600, 400)
    assert ann.objects[0].name == "car" and ann.objects[0].box == (183.0, 1.0, 592.0, 338.0)
    assert not ann.objects[0].difficult
    assert image_number("2014_000123") == 123


def test_select_split_disjoint_deterministic_and_filtered():
    anns = [parse_voc(XML.format(id=i, cls="dog" if n % 5 == 0 else "person")) for n, i in enumerate(ids(50))]
    s1 = select_split(anns, 10, 10, seed=0)
    assert s1 == select_split(anns, 10, 10, seed=0)
    assert s1 != select_split(anns, 10, 10, seed=1)
    assert not set(s1["calibration"]) & set(s1["test"])
    dogs = {i for n, i in enumerate(ids(50)) if n % 5 == 0}
    assert not dogs & (set(s1["calibration"]) | set(s1["test"]))
    capped = select_split(anns, 5, 5, seed=0, max_number=20)
    assert max(image_number(i) for i in capped["calibration"] + capped["test"]) <= 20
    with pytest.raises(ValueError):
        select_split(anns, 30, 30, seed=0)


class FakeRanges:
    """In-memory server for Range requests: `size_of` and `fetch` like http_size / http_fetch."""

    def __init__(self, parts: dict[str, bytes], fail: dict[tuple[str, int], list[str]] | None = None, jitter: float = 0.0):
        self.parts = parts
        self.fail = fail or {}  # (url, start) -> planned failures, consumed in order
        self.jitter = jitter
        self.calls: list[tuple[str, int, int]] = []
        self.lock = threading.Lock()
        self.rng = np.random.default_rng(0)

    def size_of(self, url: str, timeout: float) -> int:
        if url not in self.parts:
            raise ConnectionError(f"unknown {url}")
        return len(self.parts[url])

    def fetch(self, url: str, start: int, end: int, timeout: float) -> bytes:
        with self.lock:
            self.calls.append((url, start, end))
            plan = self.fail.get((url, start), [])
            failure = plan.pop(0) if plan else None
            delay = float(self.rng.uniform(0, self.jitter))
        time.sleep(delay)  # completions arrive out of order
        if failure == "timeout":
            raise TimeoutError("The read operation timed out")
        if failure == "short":
            raise ConnectionError("short read")
        return self.parts[url][start : end + 1]


def make_archive_parts(n_images: int, n_parts: int = 3) -> dict[str, bytes]:
    """Tiny archive with the real layout (annotations -> jpg -> original), split like `split`."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:

        def add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        add("PASCALRAW/annotations/.DS_Store", b"mac")  # real archive: these come first
        add("PASCALRAW/annotations/.git/config", b"[core]")
        add("PASCALRAW/annotations/.git/objects/00/0234bc", b"blob")
        for i in ids(n_images):
            add(f"PASCALRAW/annotations/{i}.xml", XML.format(id=i, cls="car").encode())
        add("PASCALRAW/annotations/._2014_000001.xml", b"appledouble")
        for i in ids(n_images):
            add(f"PASCALRAW/jpg/{i}.jpg", b"jpg")
        add("PASCALRAW/original/.DS_Store", b"mac")
        for i in ids(n_images):  # real archive: full-res JPGs come before the RAW files
            add(f"PASCALRAW/original/jpg/{i}.jpg", b"full-res jpg")
            add(f"PASCALRAW/original/jpg/._{i}.jpg", b"appledouble")
        for i in ids(n_images):
            add(f"PASCALRAW/original/nef/{i}.NEF", f"nef-{i}".encode() * 100)
    data = buf.getvalue()
    size = len(data) // n_parts + 1
    return {f"https://example/{PART_NAMES[k]}": data[k * size : (k + 1) * size] for k in range(n_parts)}


QUIET = {"sleep": lambda s: None, "log": lambda m: None}


def test_fetch_subset_streams_only_selected_files(tmp_path):
    server = FakeRanges(make_archive_parts(n_images=30), jitter=0.002)
    kw = {"urls": list(server.parts), "fetch": server.fetch, "size_of": server.size_of, "workers": 4, "chunk_bytes": 1000, **QUIET}
    out = tmp_path / "pascalraw"
    logs: list[str] = []
    split = fetch_subset(out, n_calibration=4, n_test=3, seed=0, **{**kw, "log": logs.append})
    sections = [m.split("'")[1] for m in logs if "archive section" in m]
    assert sections == ["annotations/", "jpg/", "original/", "original/jpg/", "original/nef/"]
    wanted = set(split["calibration"]) | set(split["test"])
    assert len(wanted) == 7
    assert {p.stem for p in (out / "raw").glob("*.nef")} == wanted
    assert len(load_annotations(out)) == 30 and not (out / "annotations").exists()
    assert not list(out.rglob("._*")) and not list(out.rglob("*.part"))
    some = sorted(wanted)[0]
    assert (out / "raw" / f"{some}.nef").read_bytes() == f"nef-{some}".encode() * 100
    assert json.loads((out / "split.json").read_text())["params"]["seed"] == 0

    # Resume: delete one file; a rerun restores it and keeps the same split.
    (out / "raw" / f"{some}.nef").unlink()
    assert fetch_subset(out, n_calibration=4, n_test=3, seed=0, **kw) == split
    assert (out / "raw" / f"{some}.nef").exists()

    # Complete: no network needed (the server is never asked).
    server.calls.clear()
    assert fetch_subset(out, n_calibration=4, n_test=3, seed=0, **{**kw, "urls": ["https://example/none"]}) == split
    assert server.calls == []

    # Changed parameters must not silently reuse the old split.
    with pytest.raises(ValueError):
        fetch_subset(out, n_calibration=5, n_test=3, seed=0, **kw)


def test_fetch_subset_raises_if_selected_files_missing(tmp_path):
    parts = make_archive_parts(n_images=10)
    truncated = dict(list(parts.items())[:-1])  # last part (with the tail RAW files) never arrives
    server = FakeRanges(truncated)
    with pytest.raises((RuntimeError, tarfile.ReadError, EOFError)):
        fetch_subset(tmp_path / "out", 5, 5, 0, urls=list(truncated), fetch=server.fetch, size_of=server.size_of,
                     workers=2, chunk_bytes=500, **QUIET)


def test_parallel_stream_is_ordered_and_survives_failures():
    rng = np.random.default_rng(0)
    parts = {"u1": rng.bytes(5000), "u2": rng.bytes(3003)}
    fail = {("u1", 1000): ["timeout", "short"], ("u2", 2000): ["timeout"], ("u1", 0): ["short"]}
    server = FakeRanges(parts, fail=fail, jitter=0.003)
    stream = ParallelRangeStream(["u1", "u2"], 4, 1000, server.fetch, server.size_of, **QUIET)
    assert stream.size == 8003 and len(stream.chunks) == 5 + 4
    assert io.BufferedReader(stream, buffer_size=256).read() == parts["u1"] + parts["u2"]
    assert stream.reconnects == 4 and stream.total == 8003
    assert ("u2", 3000, 3002) in server.calls  # last chunk is exactly the remainder


def test_parallel_stream_gives_up_after_max_retries():
    server = FakeRanges({"u": b"x" * 100}, fail={("u", 0): ["timeout"] * 10})
    stream = ParallelRangeStream(["u"], 2, 50, server.fetch, server.size_of, max_retries=3, **QUIET)
    with pytest.raises(TimeoutError):
        stream.read(10)
    stream.close()


def test_parallel_stream_does_not_retry_protocol_errors():
    def wrong_range(url, start, end, timeout):
        raise RuntimeError("server did not honour Range")

    stream = ParallelRangeStream(["u"], 2, 50, wrong_range, lambda u, t: 100, **QUIET)
    with pytest.raises(RuntimeError, match="Range"):
        stream.read(10)
    assert stream.reconnects == 0
    stream.close()


def test_parallel_stream_close_cancels_prefetch():
    server = FakeRanges({"u": b"z" * 100_000})
    stream = ParallelRangeStream(["u"], 2, 1000, server.fetch, server.size_of, **QUIET)
    stream.read(10)
    stream.close()
    time.sleep(0.05)
    assert len(server.calls) < 100  # did not download the whole resource after close
