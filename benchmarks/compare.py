"""Reproducible multi-package tracking benchmark: ``python -m benchmarks.compare``.

Runs tracky's presets and any detected competitor packages on MOTChallenge data
(MOT17, MOT20, DanceTrack, SportsMOT, or any ``<sequence>/gt/gt.txt`` layout) or on
``tracky.cache.SequenceCache`` files, scores every tracker identically with
``tracky.eval.evaluate_sequences``, and writes ``report.md``, ``results.json`` and
per-tracker MOTChallenge result files.
"""

from __future__ import annotations

import argparse
import configparser
import json
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.threads import force_single_thread

# Set before NumPy loads, so that NumPy's maths libraries use one thread.
force_single_thread()

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

import tracky  # noqa: E402
from benchmarks import competitors  # noqa: E402
from benchmarks.runner import cpu_model  # noqa: E402
from benchmarks.threads import thread_report  # noqa: E402
from tracky.cache import SequenceCache  # noqa: E402
from tracky.debug import _linear_sum_assignment_max  # noqa: E402
from tracky.eval import EvalResult, evaluate_sequences  # noqa: E402
from tracky.reid import OnnxEmbedder  # noqa: E402

TRACKY_PRESETS: tuple[str, ...] = (
    "boosttrack",
    "botsort",
    "bytetrack",
    "cbiou",
    "deepocsort",
    "hybridsort",
    "ocsort",
    "sfsort",
    "sort",
    "tracktrack",
    "tracky",
)
"""All tracky presets, in the same order as ``tracky.presets.PRESETS``."""

APPEARANCE_PRESETS: frozenset[str] = frozenset(
    {"botsort", "deepocsort", "hybridsort", "boosttrack", "tracktrack", "tracky"}
)
"""Tracky presets that can use embeddings or selective ReID."""

DISTRACTOR_CLASSES: frozenset[int] = frozenset({2, 7, 8, 12})
"""MOTChallenge classes that are removed from evaluation and whose overlaps are dropped."""

MOT20_DISTRACTOR_CLASSES: frozenset[int] = DISTRACTOR_CLASSES | {6}
"""MOT20 also ignores vehicles without a motor."""

CONSTANT_EMBEDDING_DIM = 128
"""Width of the neutral embedding given to deepocsort when appearance is off."""

MODES: tuple[str, ...] = ("boxes", "camera", "appearance", "selective")
DATASETS: tuple[str, ...] = ("mot17", "mot20", "dancetrack", "sportsmot", "mot")
COLUMNS: tuple[str, ...] = (
    "HOTA",
    "DetA",
    "AssA",
    "MOTA",
    "IDF1",
    "IDSW",
    "FPS",
    "median_ms",
    "p99_ms",
)

FramePrediction = tuple[NDArray[np.int64], NDArray[np.float32]]
Predictions = dict[str, dict[str, list[FramePrediction]]]
Timings = dict[str, dict[str, list[int]]]
Embedder = Callable[[NDArray[np.uint8], NDArray[np.float32]], NDArray[np.float32]]


@dataclass(frozen=True)
class MotRow:
    """One row of a MOTChallenge text file."""

    frame: int
    track_id: int
    x: float
    y: float
    width: float
    height: float
    score: float
    class_id: int | None
    columns: int


@dataclass
class SequenceData:
    """One sequence ready to run: detections, ground truth and optional cache data."""

    name: str
    source: str
    fps: float | None
    image_size: tuple[float, float] | None
    frame_numbers: list[int]
    detections: list[NDArray[np.float32]]
    image_paths: list[Path | None]
    raw_gt: list[list[MotRow]] | None = None
    gt_ids: list[NDArray[np.int64]] | None = None
    gt_boxes: list[NDArray[np.float32]] | None = None
    cameras: list[NDArray[np.float64] | None] | None = None
    embeddings: list[NDArray[np.float32] | None] | None = None
    timestamps: list[float] | None = None
    geometry: str = "axis_aligned"
    distractors: frozenset[int] = DISTRACTOR_CLASSES

    @property
    def frames(self) -> int:
        """Number of frames in the selected slice."""
        return len(self.frame_numbers)


@dataclass(frozen=True)
class TrackerSpec:
    """One tracker to benchmark."""

    name: str
    package: str
    tracker: str
    python: Path | None = None
    version: str | None = None


@dataclass
class RunOutcome:
    """Everything produced by running a set of trackers over the sequences."""

    predictions: Predictions
    timings: Timings
    unavailable: list[dict[str, str]]
    versions: dict[str, str | None]


def parse_mot_file(path: Path) -> list[MotRow]:
    """Read a MOTChallenge text file (blank lines and commentless rows only)."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as error:
        raise SystemExit(f"cannot read {path}: {error}") from error
    rows: list[MotRow] = []
    for index, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip().lstrip("\ufeff").strip()
        if not line:
            continue
        fields = [field.strip() for field in line.split(",")] if "," in line else line.split()
        while fields and fields[-1] == "":
            fields.pop()
        if len(fields) < 6:
            raise SystemExit(
                f"{path}:{index}: expected at least 6 columns (frame,id,x,y,w,h), got {len(fields)}"
            )
        try:
            frame = int(float(fields[0]))
            track_id = int(float(fields[1]))
            x, y, width, height = (float(value) for value in fields[2:6])
            score = float(fields[6]) if len(fields) > 6 else 1.0
            class_id = int(float(fields[7])) if len(fields) > 7 else None
        except ValueError as error:
            raise SystemExit(f"{path}:{index}: invalid MOT row: {error}") from error
        if frame < 1:
            raise SystemExit(f"{path}:{index}: frame must be at least 1, got {frame}")
        if width < 0 or height < 0:
            raise SystemExit(
                f"{path}:{index}: width and height must be non-negative, got {width} and {height}"
            )
        if not all(np.isfinite(value) for value in (x, y, width, height, score)):
            raise SystemExit(f"{path}:{index}: row contains a non-finite number")
        rows.append(
            MotRow(
                frame=frame,
                track_id=track_id,
                x=x,
                y=y,
                width=width,
                height=height,
                score=score,
                class_id=class_id,
                columns=len(fields),
            )
        )
    return rows


def _group_rows(rows: Sequence[MotRow]) -> dict[int, list[MotRow]]:
    """Group rows by their 1-based frame number, preserving order."""
    grouped: dict[int, list[MotRow]] = {}
    for row in rows:
        grouped.setdefault(row.frame, []).append(row)
    return grouped


def _detection_array(rows: Sequence[MotRow]) -> NDArray[np.float32]:
    """Build ``[N, 6]`` detections from MOT rows: x1, y1, x2, y2, score, class 0."""
    if not rows:
        return np.empty((0, 6), dtype=np.float32)
    array = np.empty((len(rows), 6), dtype=np.float32)
    for index, row in enumerate(rows):
        array[index] = (
            row.x,
            row.y,
            row.x + row.width,
            row.y + row.height,
            row.score,
            0.0,
        )
    return array


def _mot_boxes(rows: Sequence[MotRow]) -> NDArray[np.float64]:
    """Convert MOT rows to ``[N, 4]`` corner boxes."""
    if not rows:
        return np.empty((0, 4), dtype=np.float64)
    return np.asarray(
        [[row.x, row.y, row.x + row.width, row.y + row.height] for row in rows],
        dtype=np.float64,
    )


def _read_seqinfo(folder: Path) -> dict[str, str]:
    """Read ``seqinfo.ini`` as lower-case keys, or an empty dict if it is absent."""
    path = folder / "seqinfo.ini"
    if not path.is_file():
        return {}
    parser = configparser.ConfigParser()
    try:
        parser.read(path)
    except configparser.Error:
        return {}
    if not parser.has_section("Sequence"):
        return {}
    return {key.lower(): value.strip() for key, value in parser["Sequence"].items()}


def _positive_float(value: str | None) -> float | None:
    """Parse a positive float, returning None if missing or unusable."""
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if np.isfinite(number) and number > 0 else None


def _sequence_bounds(
    info: Mapping[str, str],
) -> tuple[int | None, float | None, tuple[float, float] | None]:
    """Read seqLength, frameRate and (width, height) from seqinfo, whose keys are lower case."""
    raw_length = info.get("seqlength")
    length: int | None = None
    if raw_length:
        try:
            parsed = int(raw_length)
        except ValueError:
            parsed = 0
        if parsed > 0:
            length = parsed
    fps = _positive_float(info.get("framerate"))
    width = _positive_float(info.get("imwidth"))
    height = _positive_float(info.get("imheight"))
    size = (width, height) if width is not None and height is not None else None
    return length, fps, size


def _resolve_dets_path(folder: Path, dets_dir: Path | None) -> Path:
    """Find the detection file, preferring an explicit ``--dets-dir``."""
    if dets_dir is not None:
        candidates = [dets_dir / f"{folder.name}.txt"]
        base = folder.name.rsplit("-", 1)[0]
        if base != folder.name:
            candidates.append(dets_dir / f"{base}.txt")
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        tried = ", ".join(str(candidate) for candidate in candidates)
        raise SystemExit(
            f"no detection file for sequence {folder.name!r} in --dets-dir "
            f"{dets_dir} (tried {tried})"
        )
    path = folder / "det" / "det.txt"
    if not path.is_file():
        raise SystemExit(
            f"sequence {folder.name!r} has no det/det.txt; "
            f"pass --dets-dir DIR containing {folder.name}.txt"
        )
    return path


def _resolve_image_dir(images_dir: Path | None, folder: Path, image_dir_name: str) -> Path:
    """Find the folder holding one sequence's frames."""
    if images_dir is None:
        return folder / image_dir_name
    base = folder.name.rsplit("-", 1)[0]
    candidates = [
        images_dir / folder.name / image_dir_name,
        images_dir / f"{base}-SDP" / image_dir_name,
        images_dir / base / image_dir_name,
        images_dir / image_dir_name,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def _read_image(path: Path) -> NDArray[np.uint8]:
    """Read an RGB uint8 image with Pillow or OpenCV.

    Pillow is used first, as it is in the rest of the benchmarks. OpenCV's BGR
    ordering is converted to RGB.
    """
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        pass
    else:
        with Image.open(path) as picture:
            return np.asarray(picture.convert("RGB"), dtype=np.uint8)
    try:
        import cv2  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeError(
            "reading images needs Pillow or OpenCV; install one "
            "(`pip install pillow`) or use --mode boxes"
        ) from error
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"could not read image {path}")
    return np.ascontiguousarray(image[..., ::-1])


def _sequence_folders(root: Path) -> list[Path]:
    """The sequence folders under ``root``, also accepting root/train or root/val."""
    if not root.is_dir():
        raise SystemExit(f"dataset root does not exist or is not a directory: {root}")
    if (root / "gt" / "gt.txt").is_file():
        return [root]

    def direct(folder: Path) -> list[Path]:
        return sorted(
            child
            for child in folder.iterdir()
            if child.is_dir()
            and ((child / "gt" / "gt.txt").is_file() or (child / "seqinfo.ini").is_file())
        )

    found = direct(root)
    if found:
        return found
    for split_name in ("train", "val", "test"):
        candidate = root / split_name
        if candidate.is_dir():
            nested = direct(candidate)
            if nested:
                return nested
    raise SystemExit(
        f"no MOTChallenge sequences found in {root} "
        "(expected <root>/<sequence>/gt/gt.txt and seqinfo.ini)"
    )


def load_mot_sequence(
    folder: Path,
    *,
    dets_dir: Path | None,
    images_dir: Path | None,
    half_val: bool,
    need_images: bool,
) -> SequenceData:
    """Load one MOTChallenge sequence, optionally keeping only its second half."""
    info = _read_seqinfo(folder)
    seq_length, fps, image_size = _sequence_bounds(info)
    dets_path = _resolve_dets_path(folder, dets_dir)
    gt_path = folder / "gt" / "gt.txt"
    if not gt_path.is_file():
        raise SystemExit(f"sequence {folder.name!r} has no gt/gt.txt: {gt_path}")
    det_rows = parse_mot_file(dets_path)
    gt_rows = parse_mot_file(gt_path)

    if seq_length is None:
        frames_seen = [row.frame for row in [*det_rows, *gt_rows]]
        seq_length = max(frames_seen) if frames_seen else 0
    if seq_length < 1:
        raise SystemExit(f"sequence {folder.name!r} has no frames in {dets_path} or {gt_path}")

    start_frame = seq_length // 2 + 1 if half_val else 1
    frame_numbers = list(range(start_frame, seq_length + 1))
    det_by_frame = _group_rows(det_rows)
    gt_by_frame = _group_rows(gt_rows)
    detections = [_detection_array(det_by_frame.get(frame, [])) for frame in frame_numbers]
    raw_gt = [gt_by_frame.get(frame, []) for frame in frame_numbers]

    image_dir_name = info.get("imdir") or "img1"
    image_ext = info.get("imext") or ".jpg"
    image_folder = _resolve_image_dir(images_dir, folder, image_dir_name)
    image_paths: list[Path | None] = [
        image_folder / f"{frame:06d}{image_ext}" for frame in frame_numbers
    ]
    if need_images and image_size is None and image_paths:
        first_path = image_paths[0]
        if first_path is not None:
            try:
                first = _read_image(first_path)
            except (OSError, RuntimeError):
                first = None
            if first is not None:
                image_size = (float(first.shape[1]), float(first.shape[0]))
    return SequenceData(
        name=folder.name,
        source="mot",
        fps=fps or 30.0,
        image_size=image_size,
        frame_numbers=frame_numbers,
        detections=detections,
        image_paths=image_paths,
        raw_gt=raw_gt,
    )


def load_mot_sequences(
    root: Path,
    *,
    detector: str | None,
    dets_dir: Path | None,
    images_dir: Path | None,
    half_val: bool,
    need_images: bool,
) -> list[SequenceData]:
    """Load every matching sequence under ``root``."""
    folders = _sequence_folders(root)
    if detector is not None:
        folders = [folder for folder in folders if folder.name.endswith(f"-{detector}")]
        if not folders:
            raise SystemExit(f"no sequences ending in -{detector} under {root}")
    return [
        load_mot_sequence(
            folder,
            dets_dir=dets_dir,
            images_dir=images_dir,
            half_val=half_val,
            need_images=need_images,
        )
        for folder in folders
    ]


def load_cache_sequence(path: Path, *, half_val: bool) -> SequenceData:
    """Load one ``SequenceCache`` with ground truth, optionally only its second half."""
    if not path.is_file():
        raise SystemExit(f"cache file not found: {path}")
    try:
        cache = SequenceCache.load(path)
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot load cache {path}: {error}") from error
    if not cache.has_gt:
        raise SystemExit(f"cache {path} has no ground truth; scoring needs ground truth")
    total = len(cache)
    if total < 1:
        raise SystemExit(f"cache {path} has no frames")
    start = total // 2 if half_val else 0
    indices = list(range(start, total))
    gt = cache.ground_truth()
    frame_numbers = [index + 1 for index in indices]
    detections = [
        np.ascontiguousarray(cache[index].detections, dtype=np.float32) for index in indices
    ]
    gt_ids = [np.asarray(gt[index][0], dtype=np.int64) for index in indices]
    gt_boxes = [np.asarray(gt[index][1], dtype=np.float32) for index in indices]
    cameras = [cache[index].camera for index in indices] if cache.has_cameras else None
    embeddings = [cache[index].embeddings for index in indices] if cache.has_embeddings else None
    fps = cache.fps
    timestamps: list[float] | None = None
    if fps is None and cache.has_timestamps:
        timestamps = [float(cache[index].timestamp or 0.0) for index in indices]
    elif fps is None:
        fps = 30.0
    return SequenceData(
        name=path.stem,
        source="cache",
        fps=fps,
        image_size=cache.image_size,
        frame_numbers=frame_numbers,
        detections=detections,
        image_paths=[None] * len(indices),
        gt_ids=gt_ids,
        gt_boxes=gt_boxes,
        cameras=cameras,
        embeddings=embeddings,
        timestamps=timestamps,
        geometry=cache.geometry,
    )


def _parse_envs(values: Sequence[str]) -> dict[str, Path]:
    """Parse ``--env PACKAGE=PYTHON`` entries."""
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--env must be PACKAGE=PYTHON, got {value!r}")
        package, python_text = value.split("=", 1)
        package = package.strip()
        if package not in competitors.PACKAGES:
            raise ValueError(
                f"unknown competitor package {package!r}; "
                f"known: {', '.join(competitors.PACKAGE_NAMES)}"
            )
        if package in result:
            raise ValueError(f"--env given twice for {package!r}")
        if not python_text.strip():
            raise ValueError(f"--env {package}= needs a Python path")
        python = Path(python_text.strip()).expanduser()
        if not python.exists():
            raise ValueError(f"Python path for {package!r} not found: {python}")
        result[package] = python
    return result


def _worker_script() -> Path:
    """Path of the subprocess worker script."""
    return Path(__file__).resolve().parent / "compare_worker.py"


def _probe_external(python: Path, package: str) -> dict[str, Any]:
    """Ask an external interpreter whether ``package`` is installed there."""
    completed = subprocess.run(
        [str(python), str(_worker_script()), "probe", package],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise SystemExit(f"could not probe {package!r} with {python}: {detail or 'no output'}")
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise SystemExit(f"probe of {package!r} with {python} printed nothing")
    try:
        return dict(json.loads(lines[-1]))
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"probe of {package!r} with {python} gave invalid JSON: {error}"
        ) from error


def discover_competitors(envs: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    """Version and availability of every known competitor package."""
    found: dict[str, dict[str, Any]] = {}
    for package in competitors.PACKAGE_NAMES:
        if package in envs:
            python = envs[package]
            probe = _probe_external(python, package)
            if not probe.get("available"):
                raise SystemExit(f"package {package!r} is not installed in {python}")
            found[package] = {
                "package": package,
                "installed": True,
                "version": probe.get("version"),
                "python": str(python),
                "external": True,
            }
        elif competitors.available_in_current(package):
            found[package] = {
                "package": package,
                "installed": True,
                "version": competitors.package_version(package),
                "python": None,
                "external": False,
            }
        else:
            found[package] = {
                "package": package,
                "installed": False,
                "version": None,
                "python": None,
                "external": False,
            }
    return found


def _build_available_specs(
    availability: Mapping[str, Mapping[str, Any]],
) -> dict[str, TrackerSpec]:
    """All trackers available now, by CLI name."""
    specs: dict[str, TrackerSpec] = {}
    for preset in TRACKY_PRESETS:
        specs[f"tracky-{preset}"] = TrackerSpec(
            name=f"tracky-{preset}",
            package="tracky",
            tracker=preset,
            version=tracky.__version__,
        )
    for package in competitors.PACKAGE_NAMES:
        info = availability[package]
        if not info.get("installed"):
            continue
        python_text = info.get("python")
        python = Path(str(python_text)) if python_text else None
        version = info.get("version")
        for tracker in competitors.PACKAGES[package].trackers:
            name = competitors.tracker_name(package, tracker)
            specs[name] = TrackerSpec(
                name=name,
                package=package,
                tracker=tracker,
                python=python,
                version=str(version) if version is not None else None,
            )
    return specs


def _all_known_names() -> list[str]:
    """Every tracker name that could exist, installed or not."""
    names = [f"tracky-{preset}" for preset in TRACKY_PRESETS]
    for package in competitors.PACKAGE_NAMES:
        names.extend(
            competitors.tracker_name(package, tracker)
            for tracker in competitors.PACKAGES[package].trackers
        )
    return names


def _select_specs(
    requested: Sequence[str],
    available_specs: Mapping[str, TrackerSpec],
) -> list[TrackerSpec]:
    """Resolve ``--trackers`` (or the default: everything available)."""
    if not requested:
        return list(available_specs.values())
    selected: list[TrackerSpec] = []
    known = set(_all_known_names())
    for name in requested:
        if name in available_specs:
            selected.append(available_specs[name])
            continue
        if name in known:
            package = name.split("-", 1)[0]
            raise SystemExit(
                f"tracker {name!r} needs package {package!r}, which is not installed "
                f"in this environment; install it or pass --env {package}=<python>"
            )
        raise SystemExit(f"unknown tracker {name!r}; known trackers: {', '.join(sorted(known))}")
    return selected


def _unsupported_reason(
    spec: TrackerSpec, mode: str, sequences: Sequence[SequenceData]
) -> str | None:
    """Why ``spec`` cannot run in ``mode``, or None if it can."""
    if spec.package == "tracky":
        if mode in ("appearance", "selective") and spec.tracker not in APPEARANCE_PRESETS:
            return f"preset {spec.tracker!r} does not use appearance"
        return None
    info = competitors.PACKAGES[spec.package]
    if mode in ("appearance", "selective"):
        return f"{spec.package} has no ONNX appearance adapter in this benchmark"
    if mode == "camera":
        if spec.tracker not in info.camera_trackers:
            return f"{spec.name} has no camera motion compensation"
        if all(all(path is None for path in sequence.image_paths) for sequence in sequences):
            return "camera mode needs image files, but the input has none"
    return None


def _tracky_options(preset: str, mode: str) -> dict[str, Any]:
    """Tracker options for a tracky preset in one mode."""
    if mode in ("boxes", "camera"):
        return {}
    if preset == "deepocsort":
        return {}
    if preset == "tracky":
        return {"reid": True}
    if preset in APPEARANCE_PRESETS:
        return {"appearance": True}
    raise ValueError(f"preset {preset!r} does not use appearance")


@dataclass
class FrameContext:
    """Everything one tracker may need for one frame."""

    dets: NDArray[np.float32]
    image_rgb: NDArray[np.uint8] | None
    image_bgr: NDArray[np.uint8] | None
    camera: NDArray[np.float64] | None
    embeddings: NDArray[np.float32] | None
    box_embeddings: NDArray[np.float32] | None
    timestamp: float


FrameUpdate = Callable[[FrameContext], FramePrediction]


def _make_local_update(
    spec: TrackerSpec,
    sequence: SequenceData,
    mode: str,
    embedder: Embedder | None,
) -> FrameUpdate:
    """Create the update function for one tracker on one sequence."""
    if spec.package == "tracky":
        return _make_tracky_update(spec.tracker, sequence, mode, embedder)
    base = competitors.create_tracker(
        spec.package,
        spec.tracker,
        fps=float(sequence.fps or 30.0),
        image_size=sequence.image_size,
        mode=mode,
    )

    def update(frame: FrameContext) -> FramePrediction:
        return base(frame.dets, frame.image_bgr)

    return update


def _make_tracky_update(
    preset: str,
    sequence: SequenceData,
    mode: str,
    embedder: Embedder | None,
) -> FrameUpdate:
    """Create the update function for one tracky preset on one sequence."""
    options = _tracky_options(preset, mode)
    fps = sequence.fps
    tracker = (
        tracky.Tracker(preset, fps=float(fps), image_size=sequence.image_size, **options)
        if fps is not None
        else tracky.Tracker(preset, image_size=sequence.image_size, **options)
    )
    has_cached_embeddings = sequence.embeddings is not None

    def update(frame: FrameContext) -> FramePrediction:
        kwargs: dict[str, Any] = {}
        if fps is None:
            kwargs["timestamp"] = frame.timestamp
        if mode == "camera":
            kwargs["camera"] = frame.camera
        if mode in ("boxes", "camera"):
            if preset == "deepocsort":
                kwargs["embeddings"] = frame.box_embeddings
        elif mode == "appearance" or has_cached_embeddings:
            kwargs["embeddings"] = frame.embeddings
        else:
            kwargs["image"] = frame.image_rgb
            kwargs["embedder"] = embedder
        tracks = tracker.update(frame.dets, **kwargs)
        return (
            np.asarray(tracks.ids, dtype=np.int64),
            np.asarray(tracks.boxes, dtype=np.float32),
        )

    return update


def _write_external_input(path: Path, sequence: SequenceData) -> None:
    """Write one sequence to an ``.npz`` the subprocess worker can read."""
    offsets = np.zeros(sequence.frames + 1, dtype=np.int64)
    for index, dets in enumerate(sequence.detections):
        offsets[index + 1] = offsets[index] + len(dets)
    width = sequence.detections[0].shape[1] if sequence.detections else 6
    flat = (
        np.concatenate(sequence.detections).astype(np.float32, copy=False)
        if sequence.detections
        else np.empty((0, width), dtype=np.float32)
    )
    fps = float(sequence.fps or 30.0)
    timestamps = (
        np.asarray(sequence.timestamps, dtype=np.float64)
        if sequence.timestamps is not None
        else np.asarray(sequence.frame_numbers, dtype=np.float64) / fps
    )
    image_size = (
        np.asarray(sequence.image_size, dtype=np.float64)
        if sequence.image_size is not None
        else np.zeros(2, dtype=np.float64)
    )
    image_paths = np.asarray(
        [str(path) if path is not None else "" for path in sequence.image_paths]
    )
    arrays: dict[str, NDArray[Any]] = {
        "frame_numbers": np.asarray(sequence.frame_numbers, dtype=np.int64),
        "detections": flat,
        "det_offsets": offsets,
        "timestamps": timestamps,
        "fps": np.asarray(fps, dtype=np.float64),
        "image_size": image_size,
        "image_paths": image_paths,
    }
    if sequence.cameras is not None:
        cameras = np.zeros((sequence.frames, 2, 3), dtype=np.float64)
        present = np.zeros(sequence.frames, dtype=np.bool_)
        for index, matrix in enumerate(sequence.cameras):
            if matrix is not None:
                cameras[index] = matrix
                present[index] = True
        arrays["cameras"] = cameras
        arrays["camera_present"] = present
    saver: Callable[..., None] = np.savez
    saver(path, **arrays)


def _run_external_package(
    package: str,
    python: Path,
    specs: Sequence[TrackerSpec],
    *,
    sequences: Sequence[SequenceData],
    mode: str,
    input_paths: Mapping[str, Path],
    temp_dir: Path,
) -> RunOutcome:
    """Run one competitor package in another interpreter and read its output."""
    predictions: Predictions = {spec.name: {} for spec in specs}
    timings: Timings = {spec.name: {} for spec in specs}
    unavailable: list[dict[str, str]] = []
    versions: dict[str, str | None] = {}
    request: dict[str, Any] = {
        "package": package,
        "mode": mode,
        "trackers": [spec.tracker for spec in specs],
        "sequences": [
            {"name": sequence.name, "input": str(input_paths[sequence.name])}
            for sequence in sequences
        ],
        "output_npz": str(temp_dir / f"output-{package}.npz"),
        "output_json": str(temp_dir / f"output-{package}.json"),
    }
    request_path = temp_dir / f"request-{package}.json"
    request_path.write_text(json.dumps(request, indent=2) + "\n")
    completed = subprocess.run(
        [str(python), str(_worker_script()), "run", str(request_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise SystemExit(
            f"external worker for {package!r} ({python}) failed with exit code "
            f"{completed.returncode}:\n{detail}"
        )
    output_json = Path(request["output_json"])
    output_npz = Path(request["output_npz"])
    try:
        status = json.loads(output_json.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(
            f"external worker for {package!r} did not write a valid status: {error}"
        ) from error
    errors: dict[str, str] = dict(status.get("errors", {}))
    worker_versions: dict[str, str | None] = dict(status.get("versions", {}))
    try:
        loaded = np.load(output_npz, allow_pickle=False)
    except OSError as error:
        raise SystemExit(
            f"external worker for {package!r} did not write tracks: {error}"
        ) from error
    with loaded as data:
        for spec in specs:
            if spec.tracker in errors:
                unavailable.append({"tracker": spec.name, "reason": errors[spec.tracker]})
                continue
            version = worker_versions.get(spec.tracker) or spec.version
            versions[spec.name] = str(version) if version is not None else None
            ok = True
            for sequence in sequences:
                prefix = f"{spec.tracker}::{sequence.name}"
                counts_key = f"{prefix}::counts"
                if counts_key not in data:
                    unavailable.append(
                        {
                            "tracker": spec.name,
                            "reason": "worker returned no output for this tracker",
                        }
                    )
                    ok = False
                    break
                counts = np.asarray(data[counts_key], dtype=np.int64)
                ids = np.asarray(data[f"{prefix}::ids"], dtype=np.int64)
                boxes = np.asarray(data[f"{prefix}::boxes"], dtype=np.float32)
                times = np.asarray(data[f"{prefix}::times_ns"], dtype=np.int64)
                frame_preds: list[FramePrediction] = []
                offset = 0
                for count in counts.tolist():
                    frame_preds.append(
                        (
                            ids[offset : offset + count],
                            boxes[offset : offset + count],
                        )
                    )
                    offset += count
                predictions[spec.name][sequence.name] = frame_preds
                timings[spec.name][sequence.name] = [int(value) for value in times.tolist()]
            if not ok:
                predictions.pop(spec.name, None)
                timings.pop(spec.name, None)
    return RunOutcome(
        predictions=predictions,
        timings=timings,
        unavailable=unavailable,
        versions=versions,
    )


def _run_local(  # noqa: PLR0912, PLR0915
    specs: Sequence[TrackerSpec],
    sequences: Sequence[SequenceData],
    mode: str,
    embedder: Embedder | None,
) -> RunOutcome:
    """Run all in-process trackers in lockstep, decoding each frame once."""
    predictions: Predictions = {spec.name: {} for spec in specs}
    timings: Timings = {spec.name: {} for spec in specs}
    unavailable: list[dict[str, str]] = []
    versions: dict[str, str | None] = {}
    active: list[TrackerSpec] = list(specs)
    failed: set[str] = set()

    for sequence in sequences:
        if not active:
            break
        updates: dict[str, FrameUpdate] = {}
        for spec in list(active):
            try:
                updates[spec.name] = _make_local_update(spec, sequence, mode, embedder)
            except Exception as error:
                unavailable.append(
                    {
                        "tracker": spec.name,
                        "reason": f"could not start on {sequence.name}: "
                        f"{type(error).__name__}: {error}",
                    }
                )
                failed.add(spec.name)
                active.remove(spec)
        if not updates:
            break

        needs_tracky_camera = (
            mode == "camera"
            and sequence.cameras is None
            and any(spec.package == "tracky" for spec in active)
        )
        needs_competitor_image = mode == "camera" and any(
            spec.package != "tracky" for spec in active
        )
        has_cached_embeddings = sequence.embeddings is not None
        needs_image = (
            needs_tracky_camera
            or needs_competitor_image
            or (mode in ("appearance", "selective") and not has_cached_embeddings)
        )
        motion = tracky.CameraMotion() if needs_tracky_camera else None
        needs_box_embeddings = mode in ("boxes", "camera") and any(
            spec.package == "tracky" and spec.tracker == "deepocsort" for spec in active
        )
        for tracker_name, spec in ((s.name, s) for s in active):
            versions.setdefault(tracker_name, spec.version)

        for index in range(sequence.frames):
            dets = sequence.detections[index]
            image_rgb: NDArray[np.uint8] | None = None
            image_bgr: NDArray[np.uint8] | None = None
            if needs_image:
                image_path = sequence.image_paths[index]
                if image_path is None:
                    raise SystemExit(
                        f"mode {mode!r} needs images, but sequence {sequence.name!r} "
                        "has none; use a MOTChallenge dataset with images"
                    )
                try:
                    image_rgb = _read_image(image_path)
                except (OSError, RuntimeError) as error:
                    raise SystemExit(
                        f"cannot read frame {image_path} for sequence {sequence.name!r}: {error}"
                    ) from error
                if needs_competitor_image:
                    image_bgr = np.ascontiguousarray(image_rgb[..., ::-1])

            camera_matrix: NDArray[np.float64] | None = None
            camera_ns = 0
            if mode == "camera":
                if sequence.cameras is not None:
                    camera_matrix = sequence.cameras[index]
                elif motion is not None and image_rgb is not None:
                    start = time.perf_counter_ns()
                    camera_matrix = motion.update(image_rgb, boxes=dets[:, :4])
                    camera_ns = time.perf_counter_ns() - start

            embeddings: NDArray[np.float32] | None = None
            embedding_ns = 0
            if mode == "appearance":
                if has_cached_embeddings and sequence.embeddings is not None:
                    embeddings = sequence.embeddings[index]
                else:
                    if embedder is None or image_rgb is None:
                        raise SystemExit("appearance mode needs --reid-model and images")
                    start = time.perf_counter_ns()
                    embeddings = embedder(image_rgb, dets[:, :4])
                    embedding_ns = time.perf_counter_ns() - start
            elif mode == "selective" and has_cached_embeddings and sequence.embeddings is not None:
                embeddings = sequence.embeddings[index]

            box_embeddings = (
                np.ones((len(dets), CONSTANT_EMBEDDING_DIM), dtype=np.float32)
                if needs_box_embeddings
                else None
            )
            timestamp = (
                sequence.timestamps[index]
                if sequence.timestamps is not None
                else float(sequence.frame_numbers[index]) / float(sequence.fps or 30.0)
            )
            for spec in list(active):
                update = updates[spec.name]
                frame_context = FrameContext(
                    dets=dets,
                    image_rgb=image_rgb,
                    image_bgr=image_bgr,
                    camera=camera_matrix,
                    embeddings=embeddings,
                    box_embeddings=box_embeddings,
                    timestamp=timestamp,
                )
                try:
                    start = time.perf_counter_ns()
                    ids, boxes = update(frame_context)
                    elapsed = time.perf_counter_ns() - start
                except Exception as error:
                    unavailable.append(
                        {
                            "tracker": spec.name,
                            "reason": f"failed on {sequence.name}: {type(error).__name__}: {error}",
                        }
                    )
                    failed.add(spec.name)
                    active.remove(spec)
                    continue
                if spec.package == "tracky" and mode == "camera":
                    elapsed += camera_ns
                if spec.package == "tracky" and mode == "appearance":
                    elapsed += embedding_ns
                predictions[spec.name].setdefault(sequence.name, []).append((ids, boxes))
                timings[spec.name].setdefault(sequence.name, []).append(elapsed)

    for name in failed:
        predictions.pop(name, None)
        timings.pop(name, None)
    return RunOutcome(
        predictions=predictions,
        timings=timings,
        unavailable=unavailable,
        versions=versions,
    )


def _iou_matrix(boxes_a: NDArray[np.float64], boxes_b: NDArray[np.float64]) -> NDArray[np.float64]:
    """IoU of every box of ``boxes_a`` with every box of ``boxes_b``."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    top_left = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    size = np.clip(bottom_right - top_left, 0.0, None)
    intersection = size[..., 0] * size[..., 1]
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection
    eps = float(np.finfo(np.float64).eps)
    valid = (area_a[:, None] > eps) & (area_b[None, :] > eps) & (union > eps)
    safe_union = np.where(union > 0.0, union, 1.0)
    return np.where(valid, intersection / safe_union, 0.0)


try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional speedup
    _scipy_lsa = None


def _match_max(scores: NDArray[np.float64]) -> list[tuple[int, int]]:
    """Return a maximum-weight assignment, using SciPy's C++ solver when installed."""
    if _scipy_lsa is not None:
        rows, cols = _scipy_lsa(-scores)
        return list(zip(rows.tolist(), cols.tolist(), strict=True))
    return _linear_sum_assignment_max(scores)


def _prepare_mot_frames(
    sequence: SequenceData, pred_frames: Sequence[FramePrediction]
) -> tuple[
    list[tuple[NDArray[np.int64], NDArray[np.float64]]],
    list[tuple[NDArray[np.int64], NDArray[np.float64]]],
]:
    """Apply the standard MOT pedestrian preprocessing to one sequence."""
    raw_frames = sequence.raw_gt or [[] for _ in pred_frames]
    all_rows = [row for frame in raw_frames for row in frame]
    preprocess_gt = bool(all_rows) and all(
        row.columns >= 8 and row.class_id is not None and 1 <= row.class_id <= 13
        for row in all_rows
    )
    eps = float(np.finfo(np.float64).eps)
    gt_out: list[tuple[NDArray[np.int64], NDArray[np.float64]]] = []
    pred_out: list[tuple[NDArray[np.int64], NDArray[np.float64]]] = []
    for raw_rows, (pred_ids, pred_boxes) in zip(raw_frames, pred_frames, strict=True):
        ids = np.asarray(pred_ids, dtype=np.int64).reshape(-1)
        boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
        keep = np.ones(len(ids), dtype=bool)
        if preprocess_gt and raw_rows and len(ids):
            has_distractor = any(row.class_id in sequence.distractors for row in raw_rows)
            if has_distractor:
                scores = _iou_matrix(_mot_boxes(raw_rows), boxes)
                scores = np.where(scores >= 0.5 - eps, scores, 0.0)
                for gt_index, pred_index in _match_max(scores):
                    if (
                        scores[gt_index, pred_index] > eps
                        and raw_rows[gt_index].class_id in sequence.distractors
                    ):
                        keep[pred_index] = False
        if preprocess_gt:
            kept_gt = [row for row in raw_rows if row.score != 0.0 and row.class_id == 1]
        else:
            kept_gt = list(raw_rows)
        gt_ids = np.asarray([row.track_id for row in kept_gt], dtype=np.int64)
        gt_out.append((gt_ids, _mot_boxes(kept_gt)))
        pred_out.append((ids[keep], boxes[keep]))
    return gt_out, pred_out


def _metrics(result: EvalResult) -> dict[str, int | float]:
    """Convert an EvalResult into the benchmark's reported columns."""
    return {
        "HOTA": 100.0 * result.hota,
        "DetA": 100.0 * result.deta,
        "AssA": 100.0 * result.assa,
        "MOTA": 100.0 * result.mota,
        "IDF1": 100.0 * result.idf1,
        "IDSW": result.idsw,
        "FP": result.fp,
        "FN": result.fn,
    }


def _timing_summary(
    times_by_sequence: Mapping[str, Sequence[int]],
    sequences: Sequence[SequenceData],
    warmup: int,
) -> dict[str, int | float]:
    """Median, p99 and FPS over all frames after warm-up."""
    samples: list[int] = []
    for sequence in sequences:
        values = list(times_by_sequence.get(sequence.name, []))
        samples.extend(values[warmup:])
    if not samples:
        return {
            "FPS": 0.0,
            "median_ms": 0.0,
            "p99_ms": 0.0,
            "timed_frames": 0,
        }
    array = np.asarray(samples, dtype=np.float64)
    median_ns = float(np.median(array))
    p99_ns = float(np.percentile(array, 99))
    return {
        "FPS": 1e9 / median_ns if median_ns > 0 else 0.0,
        "median_ms": median_ns / 1e6,
        "p99_ms": p99_ns / 1e6,
        "timed_frames": len(samples),
    }


def _score_tracker(
    name: str,
    sequences: Sequence[SequenceData],
    predictions: Mapping[str, Mapping[str, list[FramePrediction]]],
) -> tuple[dict[str, int | float], dict[str, dict[str, int | float]]]:
    """Score one tracker on every sequence and combined."""
    if not sequences:
        raise SystemExit("no sequences to score")
    geometry = sequences[0].geometry
    if any(sequence.geometry != geometry for sequence in sequences):
        raise SystemExit("cannot combine sequences of different box geometries")
    pairs: list[
        tuple[
            list[tuple[NDArray[np.int64], NDArray[np.float64]]],
            list[tuple[NDArray[np.int64], NDArray[np.float64]]],
        ]
    ] = []
    per_sequence: dict[str, dict[str, int | float]] = {}
    for sequence in sequences:
        pred_frames = predictions[name][sequence.name]
        if sequence.source == "mot":
            gt_frames, prepared_pred = _prepare_mot_frames(sequence, pred_frames)
        else:
            if sequence.gt_ids is None or sequence.gt_boxes is None:
                raise SystemExit(f"sequence {sequence.name!r} has no ground truth")
            gt_frames = [
                (ids, boxes.astype(np.float64))
                for ids, boxes in zip(sequence.gt_ids, sequence.gt_boxes, strict=True)
            ]
            prepared_pred = [(ids, boxes.astype(np.float64)) for ids, boxes in pred_frames]
        pairs.append((gt_frames, prepared_pred))
        one = evaluate_sequences([(gt_frames, prepared_pred)], geometry=geometry)  # type: ignore[arg-type]
        per_sequence[sequence.name] = _metrics(one)
    combined = evaluate_sequences(pairs, geometry=geometry)  # type: ignore[arg-type]
    return _metrics(combined), per_sequence


def _git_provenance() -> tuple[str | None, bool | None]:
    """The repository's HEAD commit and whether it has uncommitted changes."""
    repo = Path(__file__).resolve().parent.parent
    if not (repo / ".git").exists():
        return None, None
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None, None
    return commit or None, bool(status)


def _split_name(sequences: Sequence[SequenceData], root: Path | None) -> str:
    """Infer the dataset split from the path, such as train or val."""
    candidates: list[Path] = []
    if root is not None:
        candidates.append(root)
    candidates.extend(Path(path) for sequence in sequences for path in [sequence.name])
    for candidate in candidates:
        parts = {part.lower() for part in candidate.parts}
        for name in ("train", "val", "test"):
            if name in parts:
                return name
    return "custom"


def _environment_info(
    availability: Mapping[str, Mapping[str, Any]],
    *,
    dataset: str,
    split: str,
    half_val: bool,
    mode: str,
    warmup: int,
    timed_frames: int,
) -> dict[str, Any]:
    """Machine, software and provenance metadata for the report."""
    commit, dirty = _git_provenance()
    competitor_info = {
        package: {
            "installed": bool(info.get("installed")),
            "version": info.get("version"),
            "python": info.get("python"),
        }
        for package, info in availability.items()
    }
    competitor_versions = {
        package: info["version"] if info["installed"] else "not installed"
        for package, info in competitor_info.items()
    }
    return {
        "cpu": cpu_model(),
        "platform": platform.platform(),
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "tracky_version": tracky.__version__,
        "tracky_git_commit": commit,
        "tracky_git_dirty": dirty,
        "threads": thread_report(),
        "competitors": competitor_info,
        "competitor_versions": competitor_versions,
        "dataset": dataset,
        "split": split,
        "half_val": half_val,
        "mode": mode,
        "warmup": warmup,
        "timed_frames": timed_frames,
    }


def _competitor_note(availability: Mapping[str, Mapping[str, Any]]) -> str | None:
    """Friendly instructions when no competitor package is available."""
    if any(bool(info.get("installed")) for info in availability.values()):
        return None
    names = ", ".join(competitors.PACKAGE_NAMES)
    return (
        f"No competitor packages are installed in this environment (checked: {names}). "
        "The selected tracky presets are benchmarked (all 11 by default). To include "
        "competitors, install one (for example `pip install boxmot`) or pass "
        "`--env boxmot=/path/to/boxmot-venv/bin/python` "
        "(and likewise for trackers, supervision, norfair and similari)."
    )


def render_report(report: Mapping[str, Any]) -> str:  # noqa: PLR0915
    """Render a copy-pasteable Markdown report from the results dictionary."""
    environment: Mapping[str, Any] = report["environment"]
    settings: Mapping[str, Any] = report["settings"]
    lines: list[str] = ["# tracky benchmark report", ""]
    lines.append("Generated by `python -m benchmarks.compare`.")
    lines.append("")
    lines.append("## Environment & provenance")
    lines.append("")
    lines.append(f"- **CPU / platform**: {environment['cpu']} ({environment['platform']})")
    lines.append(f"- **OS**: {environment['os']} {environment['os_release']}")
    lines.append(f"- **Python**: {environment['python']} ({environment['python_implementation']})")
    lines.append(f"- **NumPy**: {environment['numpy']}")
    commit = environment.get("tracky_git_commit")
    dirty = environment.get("tracky_git_dirty")
    commit_text = (
        f"git commit {commit}{' (dirty)' if dirty else ''}" if commit else "git commit unavailable"
    )
    lines.append(f"- **tracky**: {environment['tracky_version']} ({commit_text})")
    for package, info in environment["competitors"].items():
        if info["installed"]:
            where = f", external python {info['python']}" if info["python"] else ""
            lines.append(f"- **{package}**: {info['version'] or 'unknown version'}{where}")
        else:
            lines.append(f"- **{package}**: not installed")
    lines.append(f"- **Dataset**: {settings['dataset']}")
    lines.append(f"- **Split**: {settings['split']}")
    lines.append(f"- **--half-val**: {str(bool(settings['half_val'])).lower()}")
    lines.append(f"- **--mode**: {settings['mode']}")
    lines.append(f"- **Warm-up frames (--warmup)**: {settings['warmup']}")
    lines.append(f"- **Timed frames**: {settings['timed_frames']}")
    lines.append(f"- **Sequences**: {len(settings['sequences'])}")
    lines.extend(
        f"  - `{seq['name']}`: {seq['frames']} frames "
        f"({seq['first_frame']}..{seq['last_frame']}, {seq['source']})"
        for seq in settings["sequences"]
    )
    threads = environment["threads"]
    variables = threads.get("variables", {})
    lines.append(
        "- **Thread limits**: "
        + ", ".join(f"{key}={value}" for key, value in variables.items())
        + f" (set before NumPy import: {str(bool(threads.get('set_before_numpy'))).lower()})"
    )
    if settings.get("command"):
        lines.append(f"- **Command**: `{settings['command']}`")
    lines.append("")

    note = report.get("competitor_note")
    if note:
        lines.append("## Competitors")
        lines.append("")
        lines.append(str(note))
        lines.append("")
    notes = report.get("notes") or []
    if notes:
        lines.append("## Notes")
        lines.append("")
        lines.extend(f"- {note_item}" for note_item in notes)
        lines.append("")
    unavailable = report.get("unavailable") or []
    if unavailable:
        lines.append("## Unavailable trackers")
        lines.append("")
        lines.extend(f"- `{item['tracker']}`: {item['reason']}" for item in unavailable)
        lines.append("")

    lines.append("## Results")
    lines.append("")
    lines.append(
        "| Tracker | Version | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FPS | median ms | p99 ms |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.extend(
        f"| `{row['tracker']}` | {row.get('version') or 'unknown'} | "
        f"{float(row['HOTA']):.2f} | {float(row['DetA']):.2f} | "
        f"{float(row['AssA']):.2f} | {float(row['MOTA']):.2f} | "
        f"{float(row['IDF1']):.2f} | {int(row['IDSW'])} | "
        f"{float(row['FPS']):.2f} | {float(row['median_ms']):.4f} | "
        f"{float(row['p99_ms']):.4f} |"
        for row in report["results"]
    )
    lines.append("")
    lines.append(
        "Higher is better for HOTA, DetA, AssA, MOTA, IDF1 and FPS; "
        "lower is better for IDSW, median ms and p99 ms."
    )
    lines.append("")

    lines.append("## Per-sequence results")
    lines.append("")
    lines.append(
        "| Sequence | Tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | "
        "FPS | median ms | p99 ms |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["results"]:
        for seq_name in settings["sequence_names"]:
            entry = row["per_sequence"][seq_name]
            lines.append(
                f"| `{seq_name}` | `{row['tracker']}` | "
                f"{float(entry['HOTA']):.2f} | {float(entry['DetA']):.2f} | "
                f"{float(entry['AssA']):.2f} | {float(entry['MOTA']):.2f} | "
                f"{float(entry['IDF1']):.2f} | {int(entry['IDSW'])} | "
                f"{float(entry['FPS']):.2f} | {float(entry['median_ms']):.4f} | "
                f"{float(entry['p99_ms']):.4f} |"
            )
    lines.append("")
    lines.append("Per-tracker MOTChallenge result files are in `tracks/<tracker>/<sequence>.txt`.")
    lines.append("")
    return "\n".join(lines)


def _write_mot_tracks(
    output_dir: Path,
    spec: TrackerSpec,
    sequences: Sequence[SequenceData],
    predictions: Mapping[str, list[FramePrediction]],
) -> None:
    """Write one tracker's MOTChallenge result files for external re-scoring."""
    folder = output_dir / "tracks" / spec.name
    folder.mkdir(parents=True, exist_ok=True)
    for sequence in sequences:
        lines: list[str] = []
        for frame_number, (ids, boxes) in zip(
            sequence.frame_numbers, predictions[sequence.name], strict=True
        ):
            for track_id, box in zip(ids.tolist(), boxes.tolist(), strict=True):
                if track_id < 0:
                    continue
                x1, y1, x2, y2 = box
                lines.append(
                    f"{frame_number},{track_id},{x1:.2f},{y1:.2f},"
                    f"{x2 - x1:.2f},{y2 - y1:.2f},1,-1,-1,-1\n"
                )
        (folder / f"{sequence.name}.txt").write_text("".join(lines))


def run_benchmark(  # noqa: PLR0912, PLR0915
    args: argparse.Namespace, argv: Sequence[str]
) -> int:
    """Run one benchmark described by parsed CLI arguments."""
    datasets_given = args.root is not None
    caches: list[Path] = list(args.cache or [])
    if datasets_given and caches:
        raise SystemExit("use either --root/--dataset or --cache, not both")
    if not datasets_given and not caches:
        raise SystemExit("pass --root <dir> with --dataset, or --cache <file.npz>")
    if args.warmup < 0:
        raise SystemExit("--warmup must be zero or more")
    mode: str = args.mode
    if mode not in MODES:
        raise SystemExit(f"unknown mode {mode!r}; choose one of {', '.join(MODES)}")

    try:
        envs = _parse_envs(args.env or [])
    except ValueError as error:
        raise SystemExit(str(error)) from error
    availability = discover_competitors(envs)

    need_images = mode in ("camera", "appearance", "selective")
    root: Path | None = args.root if datasets_given else None
    if caches:
        sequences = [load_cache_sequence(path, half_val=bool(args.half_val)) for path in caches]
        names = [sequence.name for sequence in sequences]
        if len(set(names)) != len(names):
            raise SystemExit("two caches have the same file stem; rename one")
    else:
        assert root is not None
        sequences = load_mot_sequences(
            root,
            detector=args.detector,
            dets_dir=args.dets_dir,
            images_dir=args.images_dir,
            half_val=bool(args.half_val),
            need_images=need_images,
        )
        if args.dataset == "mot20":
            for sequence in sequences:
                sequence.distractors = MOT20_DISTRACTOR_CLASSES
    if not sequences:
        raise SystemExit("no sequences to evaluate")

    dataset_label: str = args.dataset or ("cache" if caches else "mot")
    split = _split_name(sequences, root)
    total_frames = sum(sequence.frames for sequence in sequences)
    timed_frames = sum(max(0, sequence.frames - args.warmup) for sequence in sequences)

    embedder: Embedder | None = None
    needs_model = False
    if mode in ("appearance", "selective"):
        needs_model = any(sequence.embeddings is None for sequence in sequences)
        if needs_model:
            if args.reid_model is None:
                raise SystemExit(
                    f"--mode {mode} requires --reid-model <path.onnx> "
                    "unless every input cache already holds embeddings"
                )
            if not args.reid_model.is_file():
                raise SystemExit(f"--reid-model not found: {args.reid_model}")
            try:
                embedder = OnnxEmbedder(str(args.reid_model))
            except Exception as error:
                raise SystemExit(f"cannot open ReID model {args.reid_model}: {error}") from error
        elif args.reid_model is not None and not args.reid_model.is_file():
            raise SystemExit(f"--reid-model not found: {args.reid_model}")
        if (
            mode == "selective"
            and any(sequence.embeddings is not None for sequence in sequences)
            and any(sequence.embeddings is None for sequence in sequences)
        ):
            raise SystemExit(
                "selective mode cannot mix caches with embeddings and inputs without them"
            )

    available_specs = _build_available_specs(availability)
    requested: list[str] = []
    for item in args.trackers or []:
        requested.extend(part.strip() for part in item.split(",") if part.strip())
    specs = _select_specs(requested, available_specs)

    runnable: list[TrackerSpec] = []
    unavailable: list[dict[str, str]] = []
    for spec in specs:
        reason = _unsupported_reason(spec, mode, sequences)
        if reason is None:
            runnable.append(spec)
        else:
            unavailable.append({"tracker": spec.name, "reason": reason})
    if not runnable:
        details = "; ".join(f"{item['tracker']}: {item['reason']}" for item in unavailable)
        raise SystemExit(f"no trackers can run in mode {mode!r}: {details}")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    local_specs = [spec for spec in runnable if spec.python is None]
    external_specs = [spec for spec in runnable if spec.python is not None]
    predictions: Predictions = {}
    timings: Timings = {}
    versions: dict[str, str | None] = {}

    if local_specs:
        local_outcome = _run_local(local_specs, sequences, mode, embedder)
        predictions.update(local_outcome.predictions)
        timings.update(local_outcome.timings)
        unavailable.extend(local_outcome.unavailable)
        versions.update(local_outcome.versions)

    if external_specs:
        with tempfile.TemporaryDirectory(prefix="tracky-compare-") as temp_text:
            temp_dir = Path(temp_text)
            input_paths: dict[str, Path] = {}
            for index, sequence in enumerate(sequences):
                input_path = temp_dir / f"sequence-{index:03d}.npz"
                _write_external_input(input_path, sequence)
                input_paths[sequence.name] = input_path
            by_package: dict[tuple[str, Path], list[TrackerSpec]] = {}
            for spec in external_specs:
                assert spec.python is not None
                by_package.setdefault((spec.package, spec.python), []).append(spec)
            for (package, python), package_specs in by_package.items():
                outcome = _run_external_package(
                    package,
                    python,
                    package_specs,
                    sequences=sequences,
                    mode=mode,
                    input_paths=input_paths,
                    temp_dir=temp_dir,
                )
                predictions.update(outcome.predictions)
                timings.update(outcome.timings)
                unavailable.extend(outcome.unavailable)
                versions.update(outcome.versions)

    succeeded = [
        spec
        for spec in runnable
        if spec.name in predictions
        and all(sequence.name in predictions[spec.name] for sequence in sequences)
    ]
    failed_names = {item["tracker"] for item in unavailable}
    succeeded = [spec for spec in succeeded if spec.name not in failed_names]
    if not succeeded:
        details = "; ".join(f"{item['tracker']}: {item['reason']}" for item in unavailable)
        raise SystemExit(
            "every tracker failed or was unavailable" + (f": {details}" if details else "")
        )

    for spec in succeeded:
        _write_mot_tracks(output_dir, spec, sequences, predictions[spec.name])

    results: list[dict[str, Any]] = []
    for spec in succeeded:
        metrics, per_sequence_metrics = _score_tracker(spec.name, sequences, predictions)
        timing = _timing_summary(timings[spec.name], sequences, args.warmup)
        row: dict[str, Any] = {
            "tracker": spec.name,
            "package": spec.package,
            "name": spec.tracker,
            "version": versions.get(spec.name) or spec.version,
            "env": "current" if spec.python is None else str(spec.python),
            **metrics,
            **timing,
            "per_sequence": {},
        }
        for sequence in sequences:
            row["per_sequence"][sequence.name] = {
                **per_sequence_metrics[sequence.name],
                **_timing_summary(
                    {sequence.name: timings[spec.name][sequence.name]},
                    [sequence],
                    args.warmup,
                ),
            }
        results.append(row)
    results.sort(key=lambda row: (-float(row["HOTA"]), str(row["tracker"])))

    environment = _environment_info(
        availability,
        dataset=dataset_label,
        split=split,
        half_val=bool(args.half_val),
        mode=mode,
        warmup=args.warmup,
        timed_frames=timed_frames,
    )
    competitor_note = _competitor_note(availability)
    notes: list[str] = []
    if args.warmup >= 1:
        notes.append(
            f"The first {args.warmup} frames of each sequence are excluded from "
            "timing (warm-up) but included in tracking and scoring."
        )
    if args.half_val:
        notes.append(
            "The second half of each sequence is used: frames "
            "floor(N/2)+1..N, where N is the sequence length."
        )
    if mode == "appearance":
        notes.append(
            "Full ReID embeddings are computed once per frame and their time is "
            "added to each tracky preset that uses appearance. deepocsort uses them "
            "by construction."
        )
    elif mode == "selective":
        notes.append(
            "Embedding calls happen inside each tracky tracker's update, so "
            "selective ReID cost is included in its time."
        )
    if mode in ("boxes", "camera") and any(
        spec.package == "tracky" and spec.tracker == "deepocsort" for spec in succeeded
    ):
        notes.append(
            "tracky-deepocsort needs embeddings by construction; with appearance off "
            f"it gets constant {CONSTANT_EMBEDDING_DIM}-D ones embeddings, so every "
            "pair has the same cosine and its appearance bonus is zero."
        )
    if mode == "camera":
        notes.append(
            "tracky.CameraMotion() is timed once per frame, shared by all tracky "
            "presets, and added to each tracky preset's frame time. Competitor "
            "camera motion compensation is inside its update() call."
        )

    settings: dict[str, Any] = {
        "dataset": dataset_label,
        "split": split,
        "half_val": bool(args.half_val),
        "mode": mode,
        "warmup": args.warmup,
        "timed_frames": timed_frames,
        "total_frames": total_frames,
        "root": str(root) if root is not None else None,
        "dets_dir": str(args.dets_dir) if args.dets_dir is not None else None,
        "images_dir": str(args.images_dir) if args.images_dir is not None else None,
        "reid_model": str(args.reid_model) if args.reid_model is not None else None,
        "command": " ".join(argv),
        "sequence_names": [sequence.name for sequence in sequences],
        "sequences": [
            {
                "name": sequence.name,
                "source": sequence.source,
                "frames": sequence.frames,
                "first_frame": sequence.frame_numbers[0] if sequence.frame_numbers else None,
                "last_frame": sequence.frame_numbers[-1] if sequence.frame_numbers else None,
            }
            for sequence in sequences
        ],
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "tool": "benchmarks.compare",
        "dataset": dataset_label,
        "split": split,
        "half_val": bool(args.half_val),
        "mode": mode,
        "warmup": args.warmup,
        "timed_frames": timed_frames,
        "columns": list(COLUMNS),
        "environment": environment,
        "settings": settings,
        "competitor_note": competitor_note,
        "notes": notes,
        "unavailable": unavailable,
        "results": results,
    }
    report_path = output_dir / "report.md"
    json_path = output_dir / "results.json"
    report_path.write_text(render_report(report))
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    print(render_report(report))
    print()
    print(f"Wrote {report_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote per-tracker MOT files under {output_dir / 'tracks'}")
    return 0


def parser() -> argparse.ArgumentParser:
    """The command line of ``python -m benchmarks.compare``."""
    found = argparse.ArgumentParser(
        prog="python -m benchmarks.compare",
        description=(
            "Compare tracky presets against installed competitor trackers on "
            "MOTChallenge data or SequenceCache files."
        ),
    )
    found.add_argument(
        "--dataset",
        choices=DATASETS,
        default=None,
        help="dataset family (mot17, mot20, dancetrack, sportsmot, mot)",
    )
    found.add_argument(
        "--root",
        type=Path,
        help="directory holding <sequence>/gt/gt.txt (and det/det.txt, img1, seqinfo.ini)",
    )
    found.add_argument(
        "--detector",
        help="only sequences whose name ends in -DETECTOR (for example SDP or FRCNN)",
    )
    found.add_argument(
        "--dets-dir",
        type=Path,
        help="directory of <sequence>.txt MOT-format detection files that override det/det.txt",
    )
    found.add_argument(
        "--images-dir",
        type=Path,
        help="separate images root, if images are outside --root",
    )
    found.add_argument(
        "--half-val",
        action="store_true",
        help="evaluate only the second half of each sequence",
    )
    found.add_argument(
        "--cache",
        action="append",
        type=Path,
        default=[],
        help="SequenceCache .npz file with ground truth; repeatable",
    )
    found.add_argument(
        "--mode",
        choices=MODES,
        default="boxes",
        help="boxes (default), camera, appearance or selective",
    )
    found.add_argument(
        "--trackers",
        action="append",
        default=[],
        help=(
            "comma-separated tracker names, such as "
            "tracky-tracktrack,tracky-tracky,boxmot-botsort; default: all "
            "tracky presets plus detected competitors"
        ),
    )
    found.add_argument(
        "--reid-model",
        type=Path,
        help="ONNX ReID model needed by --mode appearance and --mode selective",
    )
    found.add_argument(
        "--warmup",
        type=int,
        default=30,
        help="frames excluded from timing at the start of each sequence (default 30)",
    )
    found.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/results"),
        help="where report.md, results.json and tracks/ are written",
    )
    found.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="PACKAGE=PYTHON",
        help=(
            "run a competitor package in another Python environment; repeatable, "
            "for example --env boxmot=/path/to/venv/bin/python"
        ),
    )
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments and run the benchmark."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    cli = parser()
    args = cli.parse_args(arguments)
    return run_benchmark(args, arguments)


if __name__ == "__main__":
    sys.exit(main())
