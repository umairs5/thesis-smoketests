import io
import json
import tarfile

import numpy as np
import pytest

from src.compander.pascalraw import (
    PART_NAMES,
    ConcatenatedHTTPStream,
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


def make_archive_parts(tmp_path, n_images: int, n_parts: int = 3) -> list[str]:
    """Tiny archive with the real layout (annotations -> jpg -> raw), split like `split`."""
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
        for i in ids(n_images):
            add(f"PASCALRAW/raw/{i}.NEF", f"nef-{i}".encode() * 100)
    data = buf.getvalue()
    size = len(data) // n_parts + 1
    urls = []
    for k in range(n_parts):
        part = tmp_path / "remote" / PART_NAMES[k]
        part.parent.mkdir(exist_ok=True)
        part.write_bytes(data[k * size : (k + 1) * size])
        urls.append(part.as_uri())
    return urls


def test_fetch_subset_streams_only_selected_files(tmp_path):
    urls = make_archive_parts(tmp_path, n_images=30)
    out = tmp_path / "pascalraw"
    split = fetch_subset(out, n_calibration=4, n_test=3, seed=0, urls=urls)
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
    assert fetch_subset(out, n_calibration=4, n_test=3, seed=0, urls=urls) == split
    assert (out / "raw" / f"{some}.nef").exists()

    # Complete: no network needed (bogus URLs are never opened).
    assert fetch_subset(out, n_calibration=4, n_test=3, seed=0, urls=["file:///nonexistent"]) == split

    # Changed parameters must not silently reuse the old split.
    with pytest.raises(ValueError):
        fetch_subset(out, n_calibration=5, n_test=3, seed=0, urls=urls)


def test_fetch_subset_raises_if_selected_files_missing(tmp_path):
    urls = make_archive_parts(tmp_path, n_images=10)
    truncated = urls[:-1]  # last part (with the tail RAW files) never arrives
    with pytest.raises((RuntimeError, tarfile.ReadError, EOFError)):
        fetch_subset(tmp_path / "out", n_calibration=5, n_test=5, seed=0, urls=truncated)


class FlakyResponse:
    def __init__(self, data: bytes, fail_after: int | None, mode: str) -> None:
        self.data, self.pos, self.fail_after, self.mode = data, 0, fail_after, mode

    def readinto(self, buffer) -> int:
        if self.fail_after is not None and self.pos >= self.fail_after:
            if self.mode == "timeout":
                raise TimeoutError("The read operation timed out")
            return 0  # server closed the connection early, silently
        stop = len(self.data) if self.fail_after is None else min(len(self.data), self.fail_after)
        n = min(len(buffer), stop - self.pos)
        buffer[:n] = self.data[self.pos : self.pos + n]
        self.pos += n
        return n

    def close(self) -> None:
        pass


class FlakyServer:
    """Each part: 1st connection closes early, 2nd times out, 3rd succeeds."""

    def __init__(self, parts: dict[str, bytes]) -> None:
        self.parts, self.opens = parts, []

    def __call__(self, url: str, offset: int, timeout: float):
        attempt = sum(u == url for u, _ in self.opens)
        self.opens.append((url, offset))
        plan = {0: (700, "eof"), 1: (900, "timeout")}.get(attempt, (None, ""))
        return FlakyResponse(self.parts[url][offset:], plan[0], plan[1]), len(self.parts[url])


def test_stream_survives_early_close_and_timeouts_without_corruption():
    rng = np.random.default_rng(0)
    parts = {"u1": rng.bytes(5000), "u2": rng.bytes(3000)}
    server = FlakyServer(parts)
    stream = ConcatenatedHTTPStream(["u1", "u2"], opener=server, sleep=lambda s: None, log=lambda m: None)
    assert io.BufferedReader(stream, buffer_size=256).read() == parts["u1"] + parts["u2"]
    assert stream.reconnects == 4
    assert server.opens == [("u1", 0), ("u1", 700), ("u1", 1600), ("u2", 0), ("u2", 700), ("u2", 1600)]


def test_stream_gives_up_after_max_retries():
    def always_timeout(url, offset, timeout):
        return FlakyResponse(b"x" * 100, 0, "timeout"), 100

    stream = ConcatenatedHTTPStream(["u"], opener=always_timeout, max_retries=3, sleep=lambda s: None, log=lambda m: None)
    with pytest.raises(TimeoutError):
        stream.read(10)


def test_stream_refuses_when_resume_is_impossible():
    calls = []

    def no_range(url, offset, timeout):
        calls.append(offset)
        if offset:
            raise RuntimeError("server did not honour Range")
        return FlakyResponse(b"y" * 100, 10, "eof"), 100

    stream = ConcatenatedHTTPStream(["u"], opener=no_range, sleep=lambda s: None, log=lambda m: None)
    with pytest.raises(RuntimeError, match="Range"):
        io.BufferedReader(stream).read()
    assert calls == [0, 10]
