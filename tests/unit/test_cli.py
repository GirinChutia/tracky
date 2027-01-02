"""The ``tracky`` command line: video I/O, rotation, timing and failures."""

# ruff: noqa: ANN401

import json
import os
import platform
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

import tracky

av = pytest.importorskip("av")
pytest.importorskip("skia")

from av.video.reformatter import (  # noqa: E402
    ColorPrimaries,
    ColorRange,
    Colorspace,
    ColorTrc,
    VideoReformatter,
)

from tracky import cli  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def write_video(
    path: Path,
    *,
    width: int = 64,
    height: int = 48,
    count: int = 4,
    times: list[float] | None = None,
    rotation: int | None = None,
    color: tuple[int, int, int] = (30, 60, 90),
    odd_codec: bool = False,
) -> None:
    """Write a small video with the given frame times and rotation metadata."""
    if times is None:
        times = [index / 10 for index in range(count)]
    count = len(times)
    time_base = Fraction(1, 1000)
    container = av.open(str(path), "w", format="mp4")
    codec = "libx264"
    pix_fmt = "yuv444p" if odd_codec else "yuv420p"
    stream = container.add_stream(codec, rate=10)
    stream.codec_context.width = width
    stream.codec_context.height = height
    stream.codec_context.pix_fmt = pix_fmt
    stream.time_base = time_base
    stream.codec_context.time_base = time_base
    if rotation is not None:
        stream.set_display_rotation(rotation)
    for index in range(count):
        frame_array = np.zeros((height, width, 3), dtype=np.uint8)
        frame_array[:, :] = color
        frame = av.VideoFrame.from_ndarray(frame_array, format="rgb24")
        frame.pts = round(times[index] * 1000)
        frame.time_base = time_base
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def read_video(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    container = av.open(str(path))
    stream = container.streams.video[0]
    info = {
        "codec": stream.codec_context.name,
        "pix_fmt": stream.codec_context.pix_fmt,
        "format": container.format.name,
        "colorspace": stream.codec_context.colorspace,
        "color_range": stream.codec_context.color_range,
        "color_primaries": stream.codec_context.color_primaries,
        "color_trc": stream.codec_context.color_trc,
    }
    frames = [
        {
            "array": frame.to_ndarray(format="rgb24"),
            "time": float(frame.pts * frame.time_base),
            "width": frame.width,
            "height": frame.height,
            "rotation": frame.rotation,
            "colorspace": frame.colorspace,
            "color_range": frame.color_range,
            "color_primaries": frame.color_primaries,
            "color_trc": frame.color_trc,
        }
        for frame in container.decode(video=0)
    ]
    container.close()
    return frames, info


def write_color_video(
    path: Path,
    colors: list[tuple[int, int, int]],
    *,
    matrix: int,
    color_range: int,
    primaries: int,
    trc: int,
) -> None:
    width, height = 64, 48
    time_base = Fraction(1, 1000)
    container = av.open(str(path), "w", format="mp4")
    stream = container.add_stream("libx264", rate=10, options={"crf": "10", "preset": "medium"})
    stream.codec_context.width = width
    stream.codec_context.height = height
    stream.codec_context.pix_fmt = "yuv420p"
    stream.codec_context.colorspace = matrix
    stream.codec_context.color_range = color_range
    stream.codec_context.color_primaries = primaries
    stream.codec_context.color_trc = trc
    stream.time_base = time_base
    stream.codec_context.time_base = time_base
    converter = VideoReformatter()
    for index, color in enumerate(colors):
        array = np.zeros((height, width, 3), dtype=np.uint8)
        array[:, :] = color
        frame = av.VideoFrame.from_ndarray(array, format="rgb24")
        frame.colorspace = Colorspace.ITU709
        frame.color_range = ColorRange.JPEG
        out = converter.reformat(
            frame,
            format="yuv420p",
            dst_colorspace=matrix,
            dst_color_range=color_range,
            dst_color_primaries=primaries,
            dst_color_trc=trc,
        )
        out.colorspace = matrix
        out.color_range = color_range
        out.color_primaries = primaries
        out.color_trc = trc
        out.pts = index * 100
        out.time_base = time_base
        for packet in stream.encode(out):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


class Recorder:
    """Fake Ultralytics model that records its inputs and can fail."""

    def __init__(self, *, oriented: bool = False, empty: bool = False) -> None:
        """Make a recorder for axis-aligned, oriented or empty results."""
        self.calls: list[tuple[np.ndarray, dict[str, Any]]] = []
        self.weights: str | None = None
        self.oriented = oriented
        self.empty = empty
        self.names = {0: "person"}
        self.fail_at: int | None = None
        self.interrupt_at: int | None = None

    def yolo(self) -> type:
        """Return a stand-in ``YOLO`` class."""
        recorder = self

        class FakeYOLO:
            def __init__(self, weights: str) -> None:
                recorder.weights = weights

            def __call__(self, image: np.ndarray, **kwargs: Any) -> list[Any]:
                recorder.calls.append((image.copy(), dict(kwargs)))
                index = len(recorder.calls) - 1
                if recorder.interrupt_at == index:
                    raise KeyboardInterrupt
                if recorder.fail_at == index:
                    raise RuntimeError("detector failed")
                if recorder.empty:
                    rows = np.empty((0, 6), dtype=np.float32)
                    boxes = SimpleNamespace(xyxy=rows[:, :4], conf=rows[:, 4], cls=rows[:, 5])
                    result = SimpleNamespace(boxes=boxes, obb=None, names={0: "person"})
                elif recorder.oriented:
                    rows = np.array([[32, 24, 20, 10, 0.0, 0.9, 0]], dtype=np.float32)
                    obb = SimpleNamespace(xywhr=rows[:, :5], conf=rows[:, 5], cls=rows[:, 6])
                    result = SimpleNamespace(boxes=None, obb=obb, names={0: "car"})
                else:
                    x = 10.0 + 5.0 * index
                    rows = np.array([[x, 10, x + 20, 40, 0.9, 0]], dtype=np.float32)
                    boxes = SimpleNamespace(xyxy=rows[:, :4], conf=rows[:, 4], cls=rows[:, 5])
                    result = SimpleNamespace(boxes=boxes, obb=None, names=recorder.names)
                return [result]

        return FakeYOLO


def install_detector(monkeypatch: pytest.MonkeyPatch, recorder: Recorder) -> None:
    module = ModuleType("ultralytics")
    module.YOLO = recorder.yolo()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", module)


def run(
    capsys: pytest.CaptureFixture[str],
    *arguments: str,
) -> tuple[int, str, str]:
    code = cli.main(["run", *arguments])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def assert_no_temp_files(tmp_path: Path, allowed: set[str]) -> None:
    assert {path.name for path in tmp_path.iterdir()} <= allowed


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--version"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == f"tracky {cli.__version__}"


def test_python_m_tracky_version() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "tracky", "--version"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "tracky" in result.stdout


def test_no_command_prints_help_and_returns_two(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 2
    captured = capsys.readouterr()
    assert "usage" in captured.out.lower()
    assert "run" in captured.out


def test_importing_cli_loads_no_heavy_modules() -> None:
    code = "import json, sys, tracky.cli; print(json.dumps(sorted(sys.modules)))"
    output = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    loaded = {name.partition(".")[0] for name in json.loads(output)}
    assert not loaded & {"skia", "av", "ultralytics"}


def test_run_writes_playable_mp4_with_the_same_frames_and_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video)
    input_frames, _ = read_video(video)
    recorder = Recorder()
    install_detector(monkeypatch, recorder)
    code, stdout, stderr = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
    assert code == 0
    assert stderr == ""
    assert "4 frames" in stdout
    assert "objects" in stdout
    assert "tracker tracky" in stdout
    assert "saved to" in stdout
    assert str(output) in stdout
    assert recorder.weights == "fake.pt"
    frames, info = read_video(output)
    assert info["codec"] == "h264"
    assert info["pix_fmt"] == "yuv420p"
    assert "mp4" in info["format"]
    assert len(frames) == len(input_frames) == 4
    for frame, original in zip(frames, input_frames, strict=True):
        assert frame["width"] == 64
        assert frame["height"] == 48
        assert frame["time"] == pytest.approx(original["time"], abs=1e-4)
    assert_no_temp_files(tmp_path, {"clip.mp4", "out.mp4"})


def test_imgsz_is_passed_only_when_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=2)
    recorder = Recorder()
    install_detector(monkeypatch, recorder)
    code, _, _ = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--imgsz",
        "960",
    )
    assert code == 0
    assert len(recorder.calls) == 2
    assert all(kwargs["imgsz"] == 960 for _, kwargs in recorder.calls)

    recorder = Recorder()
    install_detector(monkeypatch, recorder)
    code, _, _ = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--force",
    )
    assert code == 0
    assert all("imgsz" not in kwargs for _, kwargs in recorder.calls)


@pytest.mark.parametrize("value", ["31", "0", "-4", "640.5"])
def test_imgsz_is_checked(
    value: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=2)
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--imgsz",
        value,
    )
    assert code == 2
    assert len(stderr.splitlines()) == 1
    assert "imgsz" in stderr
    assert "Traceback" not in stderr
    assert not output.exists()
    assert_no_temp_files(tmp_path, {"clip.mp4"})


def test_run_help_names_every_option(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["run", "--help"]) == 0
    help_text = capsys.readouterr().out
    for option in (
        "--model",
        "--save",
        "--export",
        "--tracker",
        "--imgsz",
        "--conf",
        "--classes",
        "--no-trails",
        "--no-labels",
        "--device",
        "--force",
    ):
        assert option in help_text
    parser = cli._parser()
    run_parser = next(
        action.choices["run"]
        for action in parser._actions
        if action.dest == "command" and action.choices
    )
    for action in run_parser._actions:
        if action.option_strings:
            assert action.help
            assert action.help != "==SUPPRESS=="


def test_conf_classes_and_device_are_passed_to_the_detector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=2)
    recorder = Recorder()
    recorder.names = {0: "person", 2: "car"}
    install_detector(monkeypatch, recorder)
    code, _, _ = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--conf",
        "0.25",
        "--classes",
        "0",
        "2",
        "--device",
        "cpu",
    )
    assert code == 0
    assert len(recorder.calls) == 2
    for image, kwargs in recorder.calls:
        assert image.shape == (48, 64, 3)
        assert kwargs["verbose"] is False
        assert kwargs["conf"] == 0.25
        assert kwargs["classes"] == [0, 2]
        assert kwargs["device"] == "cpu"


def test_variable_frame_rate_times_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "vfr.mp4"
    output = tmp_path / "out.mp4"
    times = [0.0, 0.08, 0.31, 0.75]
    write_video(video, times=times)
    input_frames, _ = read_video(video)
    install_detector(monkeypatch, Recorder())
    code, _, _ = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
    assert code == 0
    frames, _ = read_video(output)
    assert len(frames) == 4
    for frame, original in zip(frames, input_frames, strict=True):
        assert frame["time"] == pytest.approx(original["time"], abs=1e-4)
    assert all(frames[index]["time"] > frames[index - 1]["time"] for index in range(1, len(frames)))


def test_non_increasing_times_are_made_increasing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "bad_times.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, times=[0.0, 0.1, 0.1, 0.05])
    install_detector(monkeypatch, Recorder())
    code, _, _ = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
    assert code == 0
    frames, _ = read_video(output)
    assert len(frames) == 4
    assert all(frames[index]["time"] > frames[index - 1]["time"] for index in range(1, len(frames)))


def test_rotation_metadata_is_honoured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "phone.mp4"
    output = tmp_path / "out.mp4"
    width, height = 32, 24
    time_base = Fraction(1, 1000)
    container = av.open(str(video), "w", format="mp4")
    stream = container.add_stream("libx264", rate=10)
    stream.codec_context.width = width
    stream.codec_context.height = height
    stream.codec_context.pix_fmt = "yuv420p"
    stream.time_base = time_base
    stream.codec_context.time_base = time_base
    stream.set_display_rotation(90)
    for index in range(2):
        array = np.zeros((height, width, 3), dtype=np.uint8)
        array[:, :] = (0, 0, 220)
        array[0:8, 0:8] = (220, 0, 0)
        frame = av.VideoFrame.from_ndarray(array, format="rgb24")
        frame.pts = index * 100
        frame.time_base = time_base
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    recorder = Recorder()
    install_detector(monkeypatch, recorder)
    code, _, _ = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
    assert code == 0
    assert recorder.calls[0][0].shape == (32, 24, 3)
    frames, _ = read_video(output)
    assert len(frames) == 2
    for frame in frames:
        assert frame["width"] == 24
        assert frame["height"] == 32
        assert frame["rotation"] == 0
    first = frames[0]["array"]
    # The red top-left corner of the coded frame becomes the bottom-left after
    # the counter-clockwise display rotation.
    assert int(first[0, 0, 2]) > int(first[0, 0, 0])
    assert int(first[30, 0, 0]) > int(first[30, 0, 2])


def test_odd_input_size_is_padded_to_even_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "odd.mp4"
    output = tmp_path / "out.mp4"
    write_video(
        video,
        width=33,
        height=21,
        count=2,
        times=[0.0, 0.1],
        odd_codec=True,
    )
    install_detector(monkeypatch, Recorder())
    code, _, _ = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
    assert code == 0
    frames, info = read_video(output)
    assert info["codec"] == "h264"
    assert info["pix_fmt"] == "yuv420p"
    assert len(frames) == 2
    assert (frames[0]["width"], frames[0]["height"]) == (34, 22)


def test_oriented_results_use_the_oriented_tracker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=3)
    install_detector(monkeypatch, Recorder(oriented=True))
    code, stdout, stderr = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
    assert code == 0
    assert stderr == ""
    assert "1 objects" in stdout
    assert "tracker tracky" in stdout
    frames, _ = read_video(output)
    assert len(frames) == 3


@pytest.mark.parametrize("suffix", ["json", "toml"])
def test_tracker_config_file_and_preset_summary(
    suffix: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=2)
    config = tracky.presets.bytetrack()
    config_path = tmp_path / f"tracker.{suffix}"
    config.save(config_path)
    install_detector(monkeypatch, Recorder())
    code, stdout, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--tracker",
        str(config_path),
    )
    assert code == 0
    assert stderr == ""
    assert f"tracker {config_path}" in stdout

    install_detector(monkeypatch, Recorder())
    code, stdout, _ = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--force",
        "--tracker",
        "bytetrack",
    )
    assert code == 0
    assert "tracker bytetrack" in stdout


def test_unknown_tracker_lists_presets_and_config_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=2)
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--tracker",
        "nope",
    )
    assert code == 2
    assert len(stderr.splitlines()) == 1
    assert "bytetrack" in stderr
    assert "tracky" in stderr
    assert ".toml" in stderr
    assert ".json" in stderr
    assert "Traceback" not in stderr
    assert not output.exists()


def test_tracker_config_geometry_mismatch_is_a_clear_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=2)
    config_path = tmp_path / "oriented.json"
    tracky.presets.bytetrack(geometry="oriented").save(config_path)
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--tracker",
        str(config_path),
    )
    assert code in (1, 2)
    assert len(stderr.splitlines()) == 1
    assert "geometry" in stderr
    assert "oriented" in stderr
    assert "Traceback" not in stderr
    assert not output.exists()
    assert_no_temp_files(tmp_path, {"clip.mp4", "oriented.json"})


@pytest.mark.parametrize("use_config", [False, True])
def test_tracker_needing_appearance_is_refused_before_model_load(
    use_config: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=2)
    loaded: list[str] = []

    class ShouldNotLoad:
        def __init__(self, weights: str) -> None:
            loaded.append(weights)

    module = ModuleType("ultralytics")
    module.YOLO = ShouldNotLoad  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    if use_config:
        config_path = tmp_path / "deep.json"
        tracky.presets.deepocsort().save(config_path)
        tracker_arg = str(config_path)
    else:
        tracker_arg = "deepocsort"
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--tracker",
        tracker_arg,
    )
    assert code in (1, 2)
    assert len(stderr.splitlines()) == 1
    assert "needs appearance vectors" in stderr
    assert "does not support yet" in stderr
    assert "use another one, such as tracky or botsort" in stderr
    assert "Traceback" not in stderr
    assert not loaded
    assert not output.exists()
    allowed = {"clip.mp4"} | ({"deep.json"} if use_config else set())
    assert_no_temp_files(tmp_path, allowed)


@pytest.mark.parametrize(
    ("matrix", "color_range", "primaries", "trc"),
    [
        ("709", "mpeg", "709", "709"),
        ("601", "mpeg", "170m", "170m"),
        ("709", "jpeg", "709", "709"),
        ("601", "jpeg", "170m", "170m"),
    ],
)
def test_colors_are_tagged_and_converted_to_bt709_limited(  # noqa: PLR0917
    matrix: str,
    color_range: str,
    primaries: str,
    trc: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    matrix_value = Colorspace.ITU709 if matrix == "709" else Colorspace.ITU601
    range_value = ColorRange.MPEG if color_range == "mpeg" else ColorRange.JPEG
    primaries_value = ColorPrimaries.BT709 if primaries == "709" else ColorPrimaries.SMPTE170M
    trc_value = ColorTrc.BT709 if trc == "709" else ColorTrc.SMPTE170M
    video = tmp_path / "colors.mp4"
    output = tmp_path / "out.mp4"
    write_color_video(
        video,
        colors,
        matrix=matrix_value,
        color_range=range_value,
        primaries=primaries_value,
        trc=trc_value,
    )
    install_detector(monkeypatch, Recorder(empty=True))
    code, _, stderr = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
    assert code == 0, stderr
    frames, info = read_video(output)
    assert info["colorspace"] == Colorspace.ITU709
    assert info["color_range"] == ColorRange.MPEG
    assert info["color_primaries"] == ColorPrimaries.BT709
    assert info["color_trc"] == ColorTrc.BT709
    assert len(frames) == 3
    for frame, color in zip(frames, colors, strict=True):
        assert frame["colorspace"] == Colorspace.ITU709
        assert frame["color_range"] == ColorRange.MPEG
        assert frame["color_primaries"] == ColorPrimaries.BT709
        assert frame["color_trc"] == ColorTrc.BT709
        pixel = frame["array"][24, 32].astype(int)
        expected = [int(channel * 0.86) for channel in color]
        assert np.abs(pixel - expected).max() <= 6, (matrix, color_range, pixel, expected)


def test_output_must_end_in_mp4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.avi"
    write_video(video, count=2)
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
    assert code in (1, 2)
    assert len(stderr.splitlines()) == 1
    assert ".mp4" in stderr
    assert "Traceback" not in stderr
    assert not output.exists()
    assert_no_temp_files(tmp_path, {"clip.mp4"})


def test_macos_import_filter_drops_duplicate_avf_lines_only(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    duplicate = (
        b"objc[123]: Class AVFVideo is implemented in both /a and /b. "
        b"One of the two will be used. Which one is undefined.\n"
    )
    with cli._quiet_imports():
        os.write(2, b"keep this line\n" + duplicate)
    captured = capfd.readouterr()
    assert "keep this line" in captured.err
    assert "Class AVFVideo" not in captured.err
    os.write(2, b"after restore\n")
    assert "after restore" in capfd.readouterr().err

    def fail_during_import() -> None:
        with cli._quiet_imports():
            os.write(2, duplicate)
            raise RuntimeError("import failed")

    with pytest.raises(RuntimeError):
        fail_during_import()
    os.write(2, b"restored after error\n")
    assert "restored after error" in capfd.readouterr().err


def test_existing_output_is_refused_without_force_and_kept_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=2)
    output.write_bytes(b"keep me")
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
    assert code in (1, 2)
    assert len(stderr.splitlines()) == 1
    assert "Traceback" not in stderr
    assert output.read_bytes() == b"keep me"
    assert_no_temp_files(tmp_path, {"clip.mp4", "out.mp4"})

    recorder = Recorder()
    recorder.fail_at = 1
    install_detector(monkeypatch, recorder)
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--force",
    )
    assert code == 1
    assert len(stderr.splitlines()) == 1
    assert output.read_bytes() == b"keep me"
    assert_no_temp_files(tmp_path, {"clip.mp4", "out.mp4"})


def test_force_overwrites_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=2)
    output.write_bytes(b"old")
    install_detector(monkeypatch, Recorder())
    code, _, _ = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--force",
    )
    assert code == 0
    frames, _ = read_video(output)
    assert len(frames) == 2


def test_output_equal_to_video_is_refused_even_with_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    write_video(video, count=2)
    original = video.read_bytes()
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(video),
        "--force",
    )
    assert code in (1, 2)
    assert len(stderr.splitlines()) == 1
    assert "Traceback" not in stderr
    assert video.read_bytes() == original
    assert {path.name for path in tmp_path.iterdir()} == {"clip.mp4"}


def test_missing_file_fails_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out.mp4"
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(
        capsys,
        str(tmp_path / "missing.mp4"),
        "--model",
        "fake.pt",
        "--save",
        str(output),
    )
    assert code in (1, 2)
    assert len(stderr.splitlines()) == 1
    assert "Traceback" not in stderr
    assert not output.exists()
    assert_no_temp_files(tmp_path, set())


def test_not_a_video_fails_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "text.txt"
    video.write_text("not a video", encoding="utf-8")
    output = tmp_path / "out.mp4"
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
    assert code in (1, 2)
    assert len(stderr.splitlines()) == 1
    assert "Traceback" not in stderr
    assert not output.exists()
    assert_no_temp_files(tmp_path, {"text.txt"})


def test_bad_preset_fails_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=2)
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--tracker",
        "nope",
    )
    assert code == 2
    assert len(stderr.splitlines()) == 1
    assert "tracker" in stderr
    assert "Traceback" not in stderr
    assert not output.exists()
    assert_no_temp_files(tmp_path, {"clip.mp4"})


def test_missing_packages_explain_what_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=2)
    for module in ("av", "skia", "ultralytics"):
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, module, None)
            code, _, stderr = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
        assert code in (1, 2)
        assert len(stderr.splitlines()) == 1
        assert 'pip install "tracky[video]"' in stderr
        assert "pip install ultralytics" in stderr
        assert "AGPL-3.0" in stderr
        assert "Traceback" not in stderr
        assert not output.exists()
        assert_no_temp_files(tmp_path, {"clip.mp4"})


def test_linux_skia_load_failure_names_system_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    write_video(video, count=2)
    real_import = cli.importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name == "skia":
            raise ImportError("libGL.so.1: cannot open shared object file")
        return real_import(name, package)

    monkeypatch.setattr(cli.importlib, "import_module", fake_import)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    code, _, stderr = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
    assert code in (1, 2)
    assert len(stderr.splitlines()) == 1
    assert "libegl1" in stderr
    assert "libgl1" in stderr
    assert "libfontconfig1" in stderr
    assert "Traceback" not in stderr
    assert not output.exists()


def test_failure_and_interrupt_leave_no_broken_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    write_video(video, count=3)
    for attribute, expected_either in (("fail_at", 1), ("interrupt_at", 130)):
        output = tmp_path / f"{attribute}.mp4"
        recorder = Recorder()
        setattr(recorder, attribute, 1)
        install_detector(monkeypatch, recorder)
        code, _, stderr = run(capsys, str(video), "--model", "fake.pt", "--save", str(output))
        if attribute == "fail_at":
            assert code == expected_either
        else:
            assert code == expected_either
        assert "Traceback" not in stderr
        assert not output.exists()
        assert_no_temp_files(tmp_path, {"clip.mp4"})
        for name in list(tmp_path.iterdir()):
            if name.suffix == ".mp4" and name.name != "clip.mp4":
                name.unlink()


def test_export_only_needs_no_skia_or_drawing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "tracks.csv"
    write_video(video, count=3)
    install_detector(monkeypatch, Recorder())

    def fail_import() -> None:
        raise AssertionError("skia must not be imported without --save")

    monkeypatch.setitem(sys.modules, "skia", None)
    monkeypatch.setattr(cli, "_import_skia", fail_import)
    code, stdout, stderr = run(capsys, str(video), "--model", "fake.pt", "--export", str(output))
    assert code == 0, stderr
    assert stderr == ""
    assert output.exists()
    assert str(output) in stdout
    assert "saved to" in stdout
    assert_no_temp_files(tmp_path, {"clip.mp4", "tracks.csv"})


def test_export_csv_mot_and_coco_use_names_times_and_rotated_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    times = [0.0, 0.08, 0.31, 0.75]
    write_video(video, times=times)
    csv_path = tmp_path / "tracks.csv"
    mot_path = tmp_path / "tracks.txt"
    coco_path = tmp_path / "tracks.json"
    recorder = Recorder()
    install_detector(monkeypatch, recorder)
    code, stdout, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--export",
        str(csv_path),
        "--export",
        str(mot_path),
        "--export",
        str(coco_path),
    )
    assert code == 0, stderr
    assert stderr == ""
    assert all(str(path) in stdout for path in (csv_path, mot_path, coco_path))
    assert "saved to" in stdout
    csv_rows = csv_path.read_text(encoding="utf-8").splitlines()
    assert csv_rows[0].startswith("frame,time_s,track_id,class_id,class_name,score,")
    assert len(csv_rows) > 1
    fields = csv_rows[1].split(",")
    frame_number = int(fields[0])
    assert 1 <= frame_number <= 4
    assert float(fields[1]) == pytest.approx(times[frame_number - 1], abs=1e-5)
    assert fields[4] == "person"
    assert {int(row.split(",")[0]) for row in csv_rows[1:]} <= {1, 2, 3, 4}
    assert max(int(row.split(",")[0]) for row in csv_rows[1:]) == 4

    mot_lines = mot_path.read_text(encoding="utf-8").splitlines()
    assert mot_lines
    assert all(len(line.split(",")) == 10 for line in mot_lines)
    result = tracky.eval.evaluate_mot(mot_path, mot_path)
    assert result.hota == pytest.approx(1.0)
    assert result.mota == pytest.approx(1.0)
    assert result.idf1 == pytest.approx(1.0)

    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    assert coco["videos"][0]["name"] == video.name == "clip.mp4"
    assert len(coco["images"]) == 4
    assert [image["file_name"] for image in coco["images"]] == [
        "000001.jpg",
        "000002.jpg",
        "000003.jpg",
        "000004.jpg",
    ]
    assert all(image["width"] == 64 and image["height"] == 48 for image in coco["images"])
    for image, expected_time in zip(coco["images"], times, strict=True):
        assert image["time_s"] == pytest.approx(expected_time, abs=1e-5)
    assert {"id": 0, "name": "person"} in coco["categories"]
    assert coco["annotations"]
    assert all(
        set(annotation)
        == {
            "id",
            "image_id",
            "video_id",
            "category_id",
            "track_id",
            "bbox",
            "area",
            "score",
            "iscrowd",
        }
        for annotation in coco["annotations"]
    )
    assert_no_temp_files(
        tmp_path,
        {"clip.mp4", "tracks.csv", "tracks.txt", "tracks.json"},
    )


def test_export_uses_rotated_video_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "phone.mp4"
    coco_path = tmp_path / "tracks.json"
    write_video(video, width=32, height=24, count=2, rotation=90)
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--export",
        str(coco_path),
    )
    assert code == 0, stderr
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    assert coco["images"][0]["width"] == 24
    assert coco["images"][0]["height"] == 32


def test_export_save_and_exports_list_all_saved_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    csv_path = tmp_path / "tracks.csv"
    json_path = tmp_path / "tracks.json"
    write_video(video, count=2)
    install_detector(monkeypatch, Recorder())
    code, stdout, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--export",
        str(csv_path),
        "--export",
        str(json_path),
    )
    assert code == 0, stderr
    assert "saved to" in stdout
    for path in (output, csv_path, json_path):
        assert str(path) in stdout
        assert path.exists()
    assert_no_temp_files(
        tmp_path,
        {"clip.mp4", "out.mp4", "tracks.csv", "tracks.json"},
    )


def test_export_requires_save_or_export_and_known_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    write_video(video, count=2)
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(capsys, str(video), "--model", "fake.pt")
    assert code == 2
    assert len(stderr.splitlines()) == 1
    assert "--export" in stderr
    assert "--save" in stderr
    assert "Traceback" not in stderr
    assert_no_temp_files(tmp_path, {"clip.mp4"})

    bad = tmp_path / "tracks.avi"
    code, _, stderr = run(capsys, str(video), "--model", "fake.pt", "--export", str(bad))
    assert code == 2
    assert len(stderr.splitlines()) == 1
    assert ".csv" in stderr
    assert ".txt" in stderr
    assert ".json" in stderr
    assert "Traceback" not in stderr
    assert not bad.exists()
    assert_no_temp_files(tmp_path, {"clip.mp4"})


def test_export_existing_file_is_refused_and_kept_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "tracks.csv"
    write_video(video, count=3)
    output.write_text("keep", encoding="utf-8")
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(capsys, str(video), "--model", "fake.pt", "--export", str(output))
    assert code == 1
    assert len(stderr.splitlines()) == 1
    assert "already exists" in stderr
    assert "Traceback" not in stderr
    assert output.read_text(encoding="utf-8") == "keep"
    assert_no_temp_files(tmp_path, {"clip.mp4", "tracks.csv"})

    recorder = Recorder()
    recorder.fail_at = 1
    install_detector(monkeypatch, recorder)
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--export",
        str(output),
        "--force",
    )
    assert code == 1
    assert len(stderr.splitlines()) == 1
    assert output.read_text(encoding="utf-8") == "keep"
    assert_no_temp_files(tmp_path, {"clip.mp4", "tracks.csv"})


def test_export_outputs_may_not_collide_with_each_other_or_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    write_video(video, count=2)
    install_detector(monkeypatch, Recorder())
    first = tmp_path / "tracks.csv"
    second = f"{tmp_path}/./tracks.csv"
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--export",
        str(first),
        "--export",
        second,
    )
    assert code == 1
    assert len(stderr.splitlines()) == 1
    assert "same file" in stderr
    assert "Traceback" not in stderr
    assert not first.exists()
    assert_no_temp_files(tmp_path, {"clip.mp4"})

    named_video = tmp_path / "clip.csv"
    write_video(named_video, count=2)
    original = named_video.read_bytes()
    code, _, stderr = run(
        capsys,
        str(named_video),
        "--model",
        "fake.pt",
        "--export",
        str(named_video),
        "--force",
    )
    assert code == 1
    assert len(stderr.splitlines()) == 1
    assert "VIDEO" in stderr
    assert "Traceback" not in stderr
    assert named_video.read_bytes() == original
    assert_no_temp_files(tmp_path, {"clip.mp4", "clip.csv"})


def test_export_rotated_boxes_to_mot_is_a_clear_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "tracks.txt"
    write_video(video, count=3)
    install_detector(monkeypatch, Recorder(oriented=True))
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--export",
        str(output),
    )
    assert code in (1, 2)
    assert len(stderr.splitlines()) == 1
    assert "rotated" in stderr
    assert "MOT" in stderr
    assert ".txt" in stderr
    assert "Traceback" not in stderr
    assert not output.exists()
    assert_no_temp_files(tmp_path, {"clip.mp4"})

    config_path = tmp_path / "oriented.json"
    tracky.presets.bytetrack(geometry="oriented").save(config_path)
    loaded: list[str] = []

    class ShouldNotLoad:
        def __init__(self, weights: str) -> None:
            loaded.append(weights)

    module = ModuleType("ultralytics")
    module.YOLO = ShouldNotLoad  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--export",
        str(output),
        "--tracker",
        str(config_path),
    )
    assert code in (1, 2)
    assert len(stderr.splitlines()) == 1
    assert "rotated" in stderr
    assert "MOT" in stderr
    assert "Traceback" not in stderr
    assert not loaded
    assert not output.exists()
    assert_no_temp_files(tmp_path, {"clip.mp4", "oriented.json"})


def test_export_failure_and_interrupt_leave_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    write_video(video, count=3)
    for attribute, expected in (("fail_at", 1), ("interrupt_at", 130)):
        output = tmp_path / f"{attribute}.mp4"
        csv_path = tmp_path / f"{attribute}.csv"
        json_path = tmp_path / f"{attribute}.json"
        output.write_bytes(b"keep video")
        csv_path.write_text("keep csv", encoding="utf-8")
        json_path.write_text("keep json", encoding="utf-8")
        recorder = Recorder()
        setattr(recorder, attribute, 1)
        install_detector(monkeypatch, recorder)
        code, _, stderr = run(
            capsys,
            str(video),
            "--model",
            "fake.pt",
            "--save",
            str(output),
            "--export",
            str(csv_path),
            "--export",
            str(json_path),
            "--force",
        )
        assert code == expected
        assert len(stderr.splitlines()) == 1
        assert "Traceback" not in stderr
        assert output.read_bytes() == b"keep video"
        assert csv_path.read_text(encoding="utf-8") == "keep csv"
        assert json_path.read_text(encoding="utf-8") == "keep json"
        assert_no_temp_files(
            tmp_path,
            {
                "clip.mp4",
                output.name,
                csv_path.name,
                json_path.name,
            },
        )
        for path in (output, csv_path, json_path):
            path.unlink()
        assert_no_temp_files(tmp_path, {"clip.mp4"})


def test_coco_write_failure_leaves_no_csv_or_mp4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    csv_path = tmp_path / "tracks.csv"
    json_path = tmp_path / "tracks.json"
    write_video(video, count=2)

    def fail_write(self: Any) -> None:
        self._file.write("{")
        raise OSError("disk full")

    monkeypatch.setattr(tracky.export.TrackWriter, "_write_coco", fail_write)
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(
        capsys,
        str(video),
        "--model",
        "fake.pt",
        "--save",
        str(output),
        "--export",
        str(csv_path),
        "--export",
        str(json_path),
    )
    assert code == 1
    assert len(stderr.splitlines()) == 1
    assert "Traceback" not in stderr
    for path in (output, csv_path, json_path):
        assert not path.exists()
    assert_no_temp_files(tmp_path, {"clip.mp4"})


@pytest.mark.skipif(sys.platform == "win32", reason="umask is POSIX")
def test_saved_video_and_exports_get_normal_and_overwritten_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    output = tmp_path / "out.mp4"
    csv_path = tmp_path / "tracks.csv"
    json_path = tmp_path / "tracks.json"
    write_video(video, count=2)
    previous = os.umask(0o022)
    try:
        install_detector(monkeypatch, Recorder())
        code, _, stderr = run(
            capsys,
            str(video),
            "--model",
            "fake.pt",
            "--save",
            str(output),
            "--export",
            str(csv_path),
            "--export",
            str(json_path),
        )
    finally:
        os.umask(previous)
    assert code == 0, stderr
    for path in (output, csv_path, json_path):
        assert path.stat().st_mode & 0o777 == 0o644

    csv_path.chmod(0o640)
    output.chmod(0o600)
    previous = os.umask(0o022)
    try:
        install_detector(monkeypatch, Recorder())
        code, _, stderr = run(
            capsys,
            str(video),
            "--model",
            "fake.pt",
            "--save",
            str(output),
            "--export",
            str(csv_path),
            "--export",
            str(json_path),
            "--force",
        )
    finally:
        os.umask(previous)
    assert code == 0, stderr
    assert output.stat().st_mode & 0o777 == 0o600
    assert csv_path.stat().st_mode & 0o777 == 0o640
    assert json_path.stat().st_mode & 0o777 == 0o644


def ignores_case(folder: Path) -> bool:
    probe = folder / "case_probe"
    probe.touch()
    try:
        return (folder / "CASE_PROBE").exists()
    finally:
        probe.unlink()


@pytest.mark.parametrize("option", ["--save", "--export"])
def test_force_never_replaces_the_video_under_another_case(
    option: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if not ignores_case(tmp_path):
        pytest.skip("the file system is case-sensitive")
    suffix = ".mp4" if option == "--save" else ".csv"
    encoded = tmp_path / "source.mp4"
    write_video(encoded, count=2)
    video = encoded.rename(tmp_path / f"clip{suffix}")
    before = video.read_bytes()
    install_detector(monkeypatch, Recorder())
    output = str(tmp_path / f"CLIP{suffix}")
    code, _, stderr = run(capsys, str(video), "--model", "fake.pt", option, output, "--force")
    assert code == 1
    assert "same file as VIDEO" in stderr
    assert video.read_bytes() == before


def test_force_never_replaces_the_video_through_a_hard_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    write_video(video, count=2)
    link = tmp_path / "link.mp4"
    link.hardlink_to(video)
    install_detector(monkeypatch, Recorder())
    code, _, stderr = run(capsys, str(video), "--model", "fake.pt", "--save", str(link), "--force")
    assert code == 1
    assert "same file as VIDEO" in stderr


@pytest.mark.parametrize("names", [("t.csv", "T.csv"), ("caf\u00e9.csv", "cafe\u0301.csv")])
def test_outputs_may_not_differ_only_in_case_or_unicode_form(
    names: tuple[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video = tmp_path / "clip.mp4"
    write_video(video, count=2)
    install_detector(monkeypatch, Recorder())
    exports = [part for name in names for part in ("--export", str(tmp_path / name))]
    code, _, stderr = run(capsys, str(video), "--model", "fake.pt", *exports, "--force")
    assert code == 1
    assert "outputs must not be the same file" in stderr
    assert_no_temp_files(tmp_path, {"clip.mp4"})


def test_long_library_errors_print_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Failing:
        def __init__(self, weights: str) -> None:
            pass

        def __call__(self, image: np.ndarray, **kwargs: Any) -> list[Any]:
            raise ValueError("Invalid device=banana\n  requested.\n\ntorch: False\nSee a page.\n")

    video = tmp_path / "clip.mp4"
    write_video(video, count=2)
    module = ModuleType("ultralytics")
    module.YOLO = Failing  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    export = str(tmp_path / "t.csv")
    code, _, stderr = run(capsys, str(video), "--model", "fake.pt", "--export", export)
    assert code == 1
    assert stderr == "tracky: frame 0: Invalid device=banana requested.\n"


@pytest.mark.parametrize("classes", [["999"], ["0", "999"]])
def test_classes_the_model_does_not_have_are_an_error(
    classes: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video = tmp_path / "clip.mp4"
    write_video(video, count=2)
    install_detector(monkeypatch, Recorder())
    export = str(tmp_path / "t.csv")
    code, _, stderr = run(
        capsys, str(video), "--model", "fake.pt", "--export", export, "--classes", *classes
    )
    assert code == 2
    assert stderr == "tracky: the model has no class 999; its class IDs are 0 to 0\n"
    assert_no_temp_files(tmp_path, {"clip.mp4"})
