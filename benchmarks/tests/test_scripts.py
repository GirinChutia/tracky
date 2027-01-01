"""The scripts that download, detect, score and compare for the README benchmark."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import time
import urllib.request
import zipfile
from email.message import Message
from pathlib import Path
from typing import Self

import numpy as np
import pytest

from benchmarks import (
    check_results,
    compare,
    datasets,
    download,
    publish,
    render_figures,
    trackeval_scores,
)


class _Response:
    """Part of a file, as a web server would send it."""

    def __init__(self, content: bytes, span: str, status: int = 206, drop: bool = False) -> None:
        first, _, last = span.removeprefix("bytes=").partition("-")
        stop = int(last) + 1 if last else len(content)
        self.part = content[int(first) : stop]
        self.status = status
        self.drop = drop
        self.headers = Message()
        if status == 206:
            self.headers["Content-Range"] = f"bytes {first}-{stop - 1}/{len(content)}"

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def read(self) -> bytes:
        if self.drop:
            raise http.client.IncompleteRead(self.part[:1])
        return self.part


def _serve(
    monkeypatch: pytest.MonkeyPatch, content: bytes, drops: int = 0, status: int = 206
) -> None:
    left = [drops]

    def urlopen(request: urllib.request.Request, timeout: float) -> _Response:
        assert timeout > 0
        left[0] -= 1
        span = request.get_header("Range")
        assert span is not None
        return _Response(content, span, status, drop=left[0] >= 0)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(time, "sleep", lambda _: None)


def test_a_dropped_connection_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, b"0123456789", drops=2)
    assert download.fetch("http://x", 2, 5) == (b"234", 10)


def test_a_connection_that_always_drops_ends_with_a_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, b"0123456789", drops=100)
    with pytest.raises(SystemExit, match="cannot download"):
        download.fetch("http://x", 0)


def test_a_server_without_partial_downloads_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, b"0123456789", status=200)
    with pytest.raises(SystemExit, match="only whole files"):
        download.fetch("http://x", 0, 1)


@pytest.mark.parametrize("partial", [b"", b"0123", b"left over from a larger file"])
def test_a_download_continues_or_starts_over(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, partial: bytes
) -> None:
    content = b"0123456789"
    _serve(monkeypatch, content)
    (tmp_path / "a.zip.partial").write_bytes(partial)
    download.download_file("http://x", tmp_path / "a.zip", hashlib.sha256(content).hexdigest())
    assert (tmp_path / "a.zip").read_bytes() == content


def test_a_damaged_download_is_removed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _serve(monkeypatch, b"0123456789")
    with pytest.raises(SystemExit, match="damaged"):
        download.download_file("http://x", tmp_path / "a.zip", "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_cutting_a_video_renumbers_frames_and_labels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        archive.writestr("M/v/gt/gt.txt", "".join(f"{i},7,0,0,5,5,1,1,1\n" for i in range(1, 6)))
        archive.writestr("M/v/seqinfo.ini", "[Sequence]\nname=v\nseqLength=5\n")
        for i in range(1, 6):
            archive.writestr(f"M/v/img1/{i:06d}.jpg", f"image {i}")
    _serve(monkeypatch, packed.getvalue())
    target = tmp_path / "v"
    download.cut_sequence("http://x", "M/v", 3, target)
    assert [path.read_text() for path in datasets.frame_paths(target)] == ["image 4", "image 5"]
    assert [path.name for path in datasets.frame_paths(target)] == ["000001.jpg", "000002.jpg"]
    assert (target / "gt" / "gt.txt").read_text() == "1,7,0,0,5,5,1,1,1\n2,7,0,0,5,5,1,1,1\n"
    assert "seqLength=2" in (target / "seqinfo.ini").read_text()


def test_archives_downloaded_whole_have_a_checksum() -> None:
    for dataset in datasets.DATASETS.values():
        assert bool(dataset.sha256) != bool(dataset.skipped)


def test_the_length_of_a_video_comes_from_seqinfo(tmp_path: Path) -> None:
    (tmp_path / "gt").mkdir()
    (tmp_path / "gt" / "gt.txt").write_text("1,1,0,0,10,10,1,1,1\n")
    (tmp_path / "seqinfo.ini").write_text("[Sequence]\nseqLength=4\nframeRate=25\n")
    (tmp_path / "boxes").mkdir()
    (tmp_path / "boxes" / f"{tmp_path.name}.txt").write_text("1,-1,0,0,10,10,0.9\n")
    found = compare.load_mot_sequence(
        tmp_path, dets_dir=tmp_path / "boxes", images_dir=None, half_val=False, need_images=False
    )
    assert found.frame_numbers == [1, 2, 3, 4]


@pytest.mark.parametrize(
    ("distractors", "kept"),
    [(compare.DISTRACTOR_CLASSES, 1), (compare.MOT20_DISTRACTOR_CLASSES, 0)],
)
def test_only_mot20_ignores_vehicles_without_a_motor(
    distractors: frozenset[int], kept: int
) -> None:
    row = compare.MotRow(1, 1, 0.0, 0.0, 10.0, 10.0, 0.0, 6, 9)
    sequence = compare.SequenceData(
        "v", "mot", 25.0, None, [1], [], [], raw_gt=[[row]], distractors=distractors
    )
    boxes = np.array([[0.0, 0.0, 10.0, 10.0]])
    _, predictions = compare._prepare_mot_frames(sequence, [(np.array([5]), boxes)])
    assert len(predictions[0][0]) == kept


def test_trackeval_uses_the_rules_of_each_dataset() -> None:
    assert trackeval_scores.benchmark_rules("mot20") == "MOT20"
    assert {trackeval_scores.benchmark_rules(key) for key in ("mot17", "sportsmot")} == {"MOT17"}


def test_ground_truth_is_limited_to_the_evaluated_frames(tmp_path: Path) -> None:
    (tmp_path / "in" / "v" / "gt").mkdir(parents=True)
    (tmp_path / "in" / "v" / "gt" / "gt.txt").write_text("1,a\n2,b\n3,c\n4,d\n")
    trackeval_scores.write_ground_truth(
        tmp_path / "in", tmp_path / "out", [{"name": "v", "first_frame": 2, "last_frame": 3}]
    )
    assert (tmp_path / "out" / "v" / "gt" / "gt.txt").read_text() == "2,b\n3,c\n"


def _session(folder: Path, names: list[str], scored: bool) -> Path:
    folder.mkdir(parents=True)
    metrics = dict.fromkeys(publish.METRICS, 50.0)
    rows = [{"tracker": n, "version": "1", "median_ms": 1, "p99_ms": 2, **metrics} for n in names]
    settings = {"sequence_names": ["v"], "total_frames": 9}
    report = {"results": rows, "settings": settings, "timed_frames": 9}
    (folder / "results.json").write_text(json.dumps(report))
    if scored:
        counts = {k: [1.0] * 19 for k in ("HOTA_TP", "HOTA_FN", "HOTA_FP", "AssA")}
        found = {n: {"combined": metrics, "sequences": {"v": counts}} for n in names}
        (folder / "trackeval.json").write_text(json.dumps({"trackers": found}))
    return folder


def test_a_tracker_missing_from_one_session_is_left_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _session(tmp_path / "s1", [publish.PRESET, "a", "b"], scored=True)
    second = _session(tmp_path / "s2", [publish.PRESET, "a", "c"], scored=False)
    found = publish.combine_dataset([first, second])
    assert set(found["trackers"]) == {publish.PRESET, "a"}
    assert "left out, missing from a session: b, c" in capsys.readouterr().out


def test_results_without_tracky_are_refused(tmp_path: Path) -> None:
    first = _session(tmp_path / "s1", [publish.PRESET, "a"], scored=True)
    second = _session(tmp_path / "s2", ["a"], scored=False)
    with pytest.raises(SystemExit, match="missing from a session: tracky-tracky"):
        publish.combine_dataset([first, second])


def test_results_that_cannot_be_compared_differ() -> None:
    ours = {"datasets": {"x": {"name": "X", "trackers": {"a": {"HOTA": 1.0}}}}}
    assert check_results.compare(ours, {"datasets": {}}, 1.0)[1] is False
    assert check_results.compare(ours, ours, 1.0)[1] is False


def test_equal_times_keep_only_the_most_accurate_tracker() -> None:
    trackers = {
        "low": {"median_us": 2, "HOTA": 50},
        "high": {"median_us": 2, "HOTA": 60},
        "slow": {"median_us": 3, "HOTA": 55},
    }
    assert render_figures.frontier(trackers) == [(2.0, 60.0)]


def test_detector_input_is_normalised_rgb(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    from benchmarks import detect  # noqa: PLC0415

    image = np.zeros((400, 720, 3), np.uint8)
    image[...] = (0, 0, 255)  # red, in OpenCV's BGR order
    cv2.imwrite(str(tmp_path / "1.png"), image)
    pixels, scale, size = detect.read(tmp_path / "1.png")
    assert (pixels.shape, scale, size) == ((3, 800, 1440), 2.0, (720, 400))
    expected = (np.array([1.0, 0.0, 0.0]) - detect.MEAN) / detect.STD
    assert pixels[:, 400, 700] == pytest.approx(expected, abs=1e-5)


def test_decoded_boxes_are_scaled_clipped_and_thinned() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from benchmarks import detect  # noqa: PLC0415

    cells = np.array([[1, 1], [1, 1], [9, 9], [5, 5]], np.float32)
    strides = np.full((4, 1), 8, np.float32)
    size = float(np.log(4.0))  # 32 pixels
    scores = (0.9, 0.8, 0.7, 0.001)
    raw = np.array([[0, 0, size, size, 1, score] for score in scores], np.float32)
    found = detect.boxes(raw, cells, strides, 2.0, (40, 40))
    # Centres 8 and 72, size 32, at half scale. The second repeats the first; the last is weak.
    assert found[:, 4] == pytest.approx([0.9, 0.7])
    assert found[0, :4] == pytest.approx([0, 0, 12, 12])
    assert found[1, :4] == pytest.approx([28, 28, 11, 11])


def test_boxes_made_with_other_settings_are_removed(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from benchmarks import detect  # noqa: PLC0415

    dataset = datasets.DATASETS["mot17"]
    folder = dataset.detections(tmp_path)
    folder.mkdir(parents=True)
    (folder / "v.txt").touch()
    detect.prepare_folder(dataset, tmp_path)
    assert not (folder / "v.txt").exists()
    (folder / "v.txt").touch()
    detect.prepare_folder(dataset, tmp_path)
    assert (folder / "v.txt").exists()


def test_every_normalisation_layer_uses_the_yolox_constant() -> None:
    torch = pytest.importorskip("torch")
    from benchmarks import yolox  # noqa: PLC0415

    with torch.device("meta"):
        model = yolox.YOLOX()
    layers = [layer for layer in model.modules() if isinstance(layer, torch.nn.BatchNorm2d)]
    assert layers
    assert {layer.eps for layer in layers} == {1e-3}
