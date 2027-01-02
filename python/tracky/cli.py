"""The ``tracky`` command line: track a video and draw the tracks."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import itertools
import math
import os
import platform
import sys
import tempfile
import time
import unicodedata
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from tracky import __version__
from tracky._temp import create_temp
from tracky.config import Config, ConfigError, uses_appearance
from tracky.presets import PRESETS

__all__ = ["main"]

_MISSING_PACKAGES = (
    "tracky run needs skia-python, PyAV and Ultralytics. Install them with: "
    'pip install "tracky[video]" and pip install ultralytics. '
    "Ultralytics has its own license (AGPL-3.0)."
)
_LINUX_SKIA = (
    "skia-python failed to load. On Linux it needs the system packages "
    f"libegl1, libgl1 and libfontconfig1. {_MISSING_PACKAGES}"
)


class _CliError(Exception):
    """A failure reported as one line, with an exit code."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class _Parser(argparse.ArgumentParser):
    """Argument parser that prints one line for errors."""

    def error(self, message: str) -> NoReturn:
        self.exit(2, f"{self.prog}: error: {message}\n")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="tracky", description="Track objects in a video and draw them.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subcommands = parser.add_subparsers(dest="command", parser_class=_Parser)
    run = subcommands.add_parser("run", help="track and draw or export one video")
    run.add_argument("video", metavar="VIDEO", help="input video file")
    run.add_argument(
        "--model", required=True, metavar="MODEL", help="Ultralytics model name or weights path"
    )
    run.add_argument("--save", default=None, metavar="OUT", help="output MP4 file")
    run.add_argument(
        "--export",
        action="append",
        default=None,
        metavar="FILE",
        help="export tracks to CSV (.csv), MOT (.txt) or COCO (.json); repeatable",
    )
    run.add_argument(
        "--tracker",
        default="tracky",
        help="preset name or path to a .toml or .json config file",
    )
    run.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="model input size in pixels, at least 32; default: model default",
    )
    run.add_argument("--conf", type=float, default=0.1, help="detection confidence threshold")
    run.add_argument(
        "--classes", nargs="+", type=int, default=None, help="only keep these class ids"
    )
    run.add_argument("--no-trails", action="store_true", help="do not draw trails")
    run.add_argument("--no-labels", action="store_true", help="do not draw labels")
    run.add_argument(
        "--device", default=None, help="device passed to Ultralytics, such as cpu or cuda:0"
    )
    run.add_argument("--force", action="store_true", help="overwrite OUT if it already exists")
    return parser


@contextlib.contextmanager
def _quiet_imports() -> Iterator[None]:
    """Drop duplicate AVF class lines from macOS imports."""
    if platform.system() != "Darwin":
        yield
        return
    saved = os.dup(2)
    with tempfile.TemporaryFile() as captured:
        sys.stderr.flush()
        os.dup2(captured.fileno(), 2)
        try:
            yield
        finally:
            with contextlib.suppress(Exception):
                sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            captured.seek(0)
            text = captured.read().decode("utf-8", "replace")
            for line in text.splitlines(keepends=True):
                if "Class AVF" in line and "is implemented in both" in line:
                    continue
                sys.stderr.write(line)
            sys.stderr.flush()


def _import_av() -> Any:  # noqa: ANN401
    try:
        return importlib.import_module("av")
    except (ImportError, OSError) as error:
        raise _CliError(_MISSING_PACKAGES, 1) from error


def _import_skia() -> None:
    try:
        importlib.import_module("skia")
    except ModuleNotFoundError as error:
        if error.name == "skia":
            raise _CliError(_MISSING_PACKAGES, 1) from error
        raise _CliError(_linux_skia(), 1) from error
    except (ImportError, OSError) as error:
        raise _CliError(_linux_skia(), 1) from error


def _linux_skia() -> str:
    if platform.system() == "Linux":
        return _LINUX_SKIA
    return f"skia-python failed to load. {_MISSING_PACKAGES}"


def _import_yolo() -> Any:  # noqa: ANN401
    try:
        module = importlib.import_module("ultralytics")
    except (ImportError, OSError) as error:
        raise _CliError(_MISSING_PACKAGES, 1) from error
    yolo = getattr(module, "YOLO", None)
    if yolo is None:
        raise _CliError(_MISSING_PACKAGES, 1)
    return yolo


def _resolve_tracker(value: str) -> tuple[Config, bool]:
    if value.lower().endswith((".toml", ".json")):
        try:
            return Config.load(value), True
        except (ConfigError, OSError) as error:
            raise _CliError(f"cannot load tracker config {value!r}: {error}", 2) from error
    if value not in PRESETS:
        raise _CliError(
            f"unknown tracker {value!r}. Presets: {', '.join(PRESETS)}; "
            "or give a .toml or .json config file",
            2,
        )
    return PRESETS[value](), False


def _one_line(message: str) -> str:
    """The first paragraph of a message on one line; libraries add long hints after it."""
    return " ".join(message.strip().split("\n\n")[0].split())


def _check_classes(classes: list[int] | None, names: object) -> None:
    """Reject class IDs the model does not have, which would silently match nothing."""
    if classes is None or not isinstance(names, (dict, list, tuple)) or not names:
        return
    known = set(names) if isinstance(names, dict) else set(range(len(names)))
    unknown = sorted(set(classes) - known)
    if unknown:
        raise _CliError(
            f"the model has no class {', '.join(map(str, unknown))}; "
            f"its class IDs are {min(known)} to {max(known)}",
            2,
        )


def _output_key(path: Path) -> tuple[Path, str]:
    """Identify an output that may not exist yet, ignoring case and Unicode form.

    Some file systems treat such names as one file, so they count as equal everywhere.
    """
    resolved = path.resolve()
    name = unicodedata.normalize("NFC", resolved.name).casefold()
    return resolved.parent, unicodedata.normalize("NFC", name)


def _validate(args: argparse.Namespace) -> None:  # noqa: PLR0912
    if not math.isfinite(args.conf) or not 0.0 <= args.conf <= 1.0:
        raise _CliError(f"conf must be between 0 and 1, got {args.conf!r}", 2)
    if args.classes is not None and any(value < 0 for value in args.classes):
        raise _CliError("classes must be zero or more", 2)
    if args.imgsz is not None and args.imgsz < 32:
        raise _CliError(f"imgsz must be at least 32, got {args.imgsz}", 2)
    video = Path(args.video)
    if not video.is_file():
        raise _CliError(f"no such video file: {args.video}", 1)
    outputs: list[tuple[str, Path]] = []
    if args.save is not None:
        if not args.save.lower().endswith(".mp4"):
            raise _CliError(f"output must end in .mp4, got {args.save!r}", 2)
        outputs.append(("--save", Path(args.save)))
    for item in args.export or []:
        path = Path(item)
        if path.suffix.lower() not in (".csv", ".txt", ".json"):
            raise _CliError(f"--export must end in .csv, .txt or .json, got {item!r}", 2)
        outputs.append(("--export", path))
    if not outputs:
        raise _CliError("give --save or at least one --export", 2)
    seen: list[tuple[Path, str]] = []
    for option, output in outputs:
        # Compare the files, not the paths: a file system can ignore case.
        if output.exists() and output.samefile(video):
            raise _CliError(f"{option} must not be the same file as VIDEO", 1)
        folder, name = _output_key(output)
        if any(
            name == other_name
            and (folder == other or (folder.exists() and other.exists() and folder.samefile(other)))
            for other, other_name in seen
        ):
            raise _CliError(f"outputs must not be the same file: {output}", 1)
        seen.append((folder, name))
        if output.exists() and not args.force:
            raise _CliError(f"output already exists: {output}; pass --force to overwrite", 1)
        if not output.parent.exists():
            raise _CliError(f"output folder does not exist: {output.parent}", 1)


def _rotation(frame: object, stream: object) -> int:
    rotation = getattr(frame, "rotation", None)
    if rotation:
        return int(rotation)
    metadata = getattr(stream, "metadata", None) or {}
    value = metadata.get("rotate")
    if value is None:
        return 0
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _upright(image: np.ndarray, rotation: int) -> np.ndarray:
    turns = round(rotation / 90) % 4
    if turns == 0:
        return image
    return np.ascontiguousarray(np.rot90(image, turns))


def _decode_frame(frame: Any, rotation: int) -> np.ndarray:  # noqa: ANN401
    """Convert a decoded frame to BGR using its own matrix and range."""
    from av.video.reformatter import ColorRange, Colorspace  # noqa: PLC0415

    if frame.colorspace in (0, 2):
        frame.colorspace = Colorspace.ITU709 if frame.height >= 720 else Colorspace.ITU601
    if frame.color_range not in (ColorRange.MPEG, ColorRange.JPEG):
        if str(frame.format.name).startswith("yuvj"):
            frame.color_range = ColorRange.JPEG
        else:
            frame.color_range = ColorRange.MPEG
    image = frame.reformat(format="bgr24").to_ndarray(format="bgr24")
    return _upright(image, rotation)


def _encode_frame(av: Any, padded: np.ndarray) -> Any:  # noqa: ANN401
    """Convert a BGR frame to limited-range BT.709 yuv420p."""
    from av.video.reformatter import (  # noqa: PLC0415
        ColorPrimaries,
        ColorRange,
        Colorspace,
        ColorTrc,
    )

    frame = av.VideoFrame.from_ndarray(padded, format="bgr24")
    frame.colorspace = Colorspace.ITU709
    frame.color_range = ColorRange.JPEG
    frame.color_primaries = ColorPrimaries.BT709
    frame.color_trc = ColorTrc.BT709
    out = frame.reformat(
        format="yuv420p",
        dst_colorspace=Colorspace.ITU709,
        dst_color_range=ColorRange.MPEG,
        dst_color_primaries=ColorPrimaries.BT709,
        dst_color_trc=ColorTrc.BT709,
    )
    out.colorspace = Colorspace.ITU709
    out.color_range = ColorRange.MPEG
    out.color_primaries = ColorPrimaries.BT709
    out.color_trc = ColorTrc.BT709
    return out


def _run(args: argparse.Namespace) -> int:  # noqa: PLR0912, PLR0915
    tracker_config, tracker_is_file = _resolve_tracker(args.tracker)
    if uses_appearance(tracker_config):
        raise _CliError(
            f"tracker {args.tracker!r} needs appearance vectors, which the command line "
            "does not support yet; use another one, such as tracky or botsort",
            2,
        )
    _validate(args)
    if tracker_config.geometry == "oriented":
        for item in args.export or []:
            if Path(item).suffix.lower() == ".txt":
                raise _CliError(
                    f"rotated boxes cannot be exported to MOT .txt: {item}; use .csv or .json", 1
                )
    wants_video = args.save is not None
    with _quiet_imports():
        av = _import_av()
        if wants_video:
            _import_skia()
        yolo_class = _import_yolo()
    from av.video.reformatter import (  # noqa: PLC0415
        ColorPrimaries,
        ColorRange,
        Colorspace,
        ColorTrc,
    )

    from tracky.tracker import Tracker  # noqa: PLC0415

    drawer_class: Any = None
    if wants_video:
        from tracky.draw import Drawer as DrawerClass  # noqa: PLC0415

        drawer_class = DrawerClass
    writer_class: Any = None
    if args.export:
        from tracky.export import TrackWriter as WriterClass  # noqa: PLC0415

        writer_class = WriterClass

    started = time.monotonic()
    try:
        yolo: Any = yolo_class(args.model)
    except Exception as error:
        raise _CliError(f"cannot load model {args.model!r}: {error}", 1) from error

    video = Path(args.video)
    output = Path(args.save) if args.save is not None else None
    export_paths = [Path(item) for item in (args.export or [])]
    input_container: Any = None
    output_container: Any = None
    output_stream: Any = None
    temp_path: Path | None = None
    writers: list[Any] = []
    try:
        try:
            input_container = av.open(str(video))
        except Exception as error:
            raise _CliError(f"cannot open {args.video} as a video", 1) from error
        streams = list(input_container.streams.video)
        if not streams:
            raise _CliError(f"{args.video} has no video stream", 1)
        stream = streams[0]
        frames = input_container.decode(video=stream.index)
        try:
            first_frame = next(frames)
        except StopIteration:
            raise _CliError(f"{args.video} has no frames", 1) from None
        except Exception as error:
            raise _CliError(f"cannot read {args.video} as a video", 1) from error
        rotation = _rotation(first_frame, stream)
        first_image = _decode_frame(first_frame, rotation)
        height = int(first_image.shape[0])
        width = int(first_image.shape[1])
        output_width = width + (width & 1)
        output_height = height + (height & 1)
        time_base = Fraction(first_frame.time_base or stream.time_base or Fraction(1, 90000))
        rate = stream.average_rate or stream.guessed_rate
        if not rate or rate <= 0:
            rate = Fraction(30)
        rate = Fraction(rate)

        if wants_video:
            assert output is not None
            try:
                temp_path = create_temp(output)
            except OSError as error:
                raise _CliError(f"cannot write to {args.save}: {error}", 1) from error
            try:
                output_container = av.open(
                    str(temp_path), "w", format="mp4", options={"movflags": "faststart"}
                )
                output_stream = output_container.add_stream(
                    "libx264", rate=rate, options={"crf": "18", "preset": "medium"}
                )
                output_stream.codec_context.width = output_width
                output_stream.codec_context.height = output_height
                output_stream.codec_context.pix_fmt = "yuv420p"
                output_stream.codec_context.colorspace = Colorspace.ITU709
                output_stream.codec_context.color_range = ColorRange.MPEG
                output_stream.codec_context.color_primaries = ColorPrimaries.BT709
                output_stream.codec_context.color_trc = ColorTrc.BT709
                output_stream.time_base = time_base
                output_stream.codec_context.time_base = time_base
            except Exception as error:
                raise _CliError(f"cannot create video writer: {error}", 1) from error

        tracker: Any = None
        drawer: Any = None
        seen: set[int] = set()
        previous_pts: int | None = None
        count = 0
        progress = sys.stderr.isatty()
        for index, frame in enumerate(itertools.chain([first_frame], frames)):
            if index == 0:
                image = first_image
            else:
                try:
                    image = _decode_frame(frame, _rotation(frame, stream))
                except Exception as error:
                    raise _CliError(f"cannot decode frame {index} of {args.video}", 1) from error
            if image.shape[:2] != (height, width):
                raise _CliError(f"frame {index} changed size", 1)
            frame_pts = frame.pts
            if frame_pts is not None:
                frame_base = Fraction(frame.time_base or time_base)
                if frame_base == time_base:
                    candidate = int(frame_pts)
                else:
                    candidate = round(Fraction(int(frame_pts)) * frame_base / time_base)
            else:
                candidate = round(Fraction(index) / (rate * time_base))
            if previous_pts is not None and candidate <= previous_pts:
                candidate = previous_pts + 1
            previous_pts = candidate
            seconds = float(Fraction(candidate) * time_base)
            try:
                kwargs: dict[str, Any] = {
                    "verbose": False,
                    "conf": args.conf,
                    "classes": args.classes,
                }
                if args.device is not None:
                    kwargs["device"] = args.device
                if args.imgsz is not None:
                    kwargs["imgsz"] = args.imgsz
                results = yolo(image, **kwargs)
                result = results[0] if isinstance(results, (list, tuple)) else results
                if tracker is None:
                    geometry = (
                        "oriented" if getattr(result, "obb", None) is not None else "axis_aligned"
                    )
                    if tracker_is_file:
                        if tracker_config.geometry != geometry:
                            raise _CliError(
                                f"tracker config geometry {tracker_config.geometry!r} does not "
                                f"match detector results ({geometry!r})",
                                2,
                            )
                        config_for_tracker = tracker_config
                    else:
                        config_for_tracker = PRESETS[args.tracker](geometry=geometry)
                    tracker = Tracker(config_for_tracker, image_size=(width, height))
                    names = getattr(result, "names", None)
                    _check_classes(args.classes, names)
                    if wants_video:
                        assert drawer_class is not None
                        drawer = drawer_class(
                            names=names,
                            trail_s=0.0 if args.no_trails else 2.4,
                            labels=not args.no_labels,
                        )
                    if export_paths and not writers:
                        if geometry == "oriented":
                            for export_path in export_paths:
                                if export_path.suffix.lower() == ".txt":
                                    raise _CliError(
                                        "rotated boxes cannot be exported to MOT .txt: "
                                        f"{export_path}; use .csv or .json",
                                        1,
                                    )
                        assert writer_class is not None
                        writers.extend(
                            writer_class(
                                export_path,
                                names=names,
                                image_size=(width, height),
                                video=video.name,
                                overwrite=args.force,
                            )
                            for export_path in export_paths
                        )
                tracks = tracker.update_from(result, timestamp=seconds)
                seen.update(int(track_id) for track_id in tracks.ids.tolist())
                for writer in writers:
                    writer.append(tracks, time=seconds)
                if wants_video:
                    drawn = drawer.draw(image, tracks, seconds)
            except KeyboardInterrupt:
                raise
            except _CliError:
                raise
            except Exception as error:
                message = str(error)
                if not message.startswith("frame "):
                    message = f"frame {index}: {message}"
                raise _CliError(message, 1) from error
            if wants_video:
                if drawn.shape[:2] == (output_height, output_width):
                    padded = drawn
                else:
                    padded = np.zeros((output_height, output_width, 3), dtype=np.uint8)
                    padded[:height, :width] = drawn
                try:
                    video_frame = _encode_frame(av, padded)
                    video_frame.pts = candidate
                    video_frame.time_base = time_base
                    for packet in output_stream.encode(video_frame):
                        output_container.mux(packet)
                except Exception as error:
                    raise _CliError(f"cannot encode frame {index}: {error}", 1) from error
            count = index + 1
            if progress and (index == 0 or index % 10 == 0):
                print(f"\r{count} frames", end="", file=sys.stderr, flush=True)

        if wants_video:
            try:
                for packet in output_stream.encode():
                    output_container.mux(packet)
            except Exception as error:
                raise _CliError(f"cannot finish video: {error}", 1) from error
            output_container.close()
            output_container = None
        input_container.close()
        input_container = None
        if progress:
            print(file=sys.stderr)
        for writer in writers:
            writer._finish()
        if wants_video:
            assert output is not None
            assert temp_path is not None
            try:
                temp_path.replace(output)
            except OSError as error:
                raise _CliError(f"cannot save {args.save}: {error}", 1) from error
            temp_path = None
        for writer in writers:
            writer._publish()
        elapsed = time.monotonic() - started
        saved = ([args.save] if args.save is not None else []) + list(args.export or [])
        print(
            f"{count} frames, {len(seen)} objects, tracker {args.tracker}, "
            f"{elapsed:.1f} s, saved to {', '.join(saved)}"
        )
        return 0
    finally:
        for writer in writers:
            with contextlib.suppress(Exception):
                writer.discard()
        if output_container is not None:
            with contextlib.suppress(Exception):
                output_container.close()
        if input_container is not None:
            with contextlib.suppress(Exception):
                input_container.close()
        if temp_path is not None:
            with contextlib.suppress(OSError):
                temp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    """Run the ``tracky`` command line and return its exit code."""
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:
        code = error.code
        return code if isinstance(code, int) else (0 if code is None else 1)
    if args.command is None:
        parser.print_help()
        return 2
    try:
        if args.command == "run":
            return _run(args)
        parser.error(f"unknown command {args.command!r}")
    except _CliError as error:
        print(f"tracky: {_one_line(error.message)}", file=sys.stderr)
        return error.code
    except KeyboardInterrupt:
        print("tracky: interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"tracky: {_one_line(str(error))}", file=sys.stderr)
        return 1
