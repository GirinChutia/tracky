"""Export tracks to CSV, MOTChallenge and COCO files.

`TrackWriter` writes one video frame per `append`, in order, including frames
without tracks. It writes to a temporary file beside the target path and
renames it on `close`, so a failed or discarded run leaves no output. The
writer exports every track the tracker returned, including tentative and lost
ones.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, TextIO, cast

import numpy as np
import numpy.typing as npt

from tracky._temp import create_temp
from tracky.tracks import Tracks

__all__ = ["TrackWriter"]

_Format = Literal["csv", "mot", "coco"]
_Geometry = Literal["axis_aligned", "oriented"]
_PATH = str | os.PathLike[str]
_FORMATS = ("csv", "mot", "coco")
_SUFFIX_FORMATS = {".csv": "csv", ".txt": "mot", ".json": "coco"}
_STATE_NAMES = ("tentative", "confirmed", "lost")
_FLOAT32_MAX = float(np.finfo(np.float32).max)
_CSV_AXIS = (
    "frame",
    "time_s",
    "track_id",
    "class_id",
    "class_name",
    "score",
    "x1",
    "y1",
    "x2",
    "y2",
    "state",
)
_CSV_ROTATED = (
    "frame",
    "time_s",
    "track_id",
    "class_id",
    "class_name",
    "score",
    "cx",
    "cy",
    "w",
    "h",
    "angle",
    "state",
)
_COCO_CHUNK_IMAGES = 1024
_COCO_CHUNK_ANNOTATIONS = 4096
_COCO_DEFAULT_CAPACITY = 1024
_COCO_FRAME_CAPACITY = 256


def _path_text(value: object) -> str:
    try:
        path = os.fspath(cast("_PATH", value))
    except TypeError:
        raise ValueError(f"path must be a string path, got {type(value).__name__}") from None
    if not isinstance(path, str):
        raise ValueError(f"path must be a string path, got {type(value).__name__}")
    if not path:
        raise ValueError("path must not be empty")
    return path


def _check_format(value: object, path: Path) -> _Format:
    if value is None:
        suffix = path.suffix.lower()
        if suffix in _SUFFIX_FORMATS:
            return cast("_Format", _SUFFIX_FORMATS[suffix])
        raise ValueError(
            f"cannot pick a format from suffix {path.suffix!r}: "
            "format must be 'csv', 'mot' or 'coco'"
        )
    if isinstance(value, str) and value in _FORMATS:
        return cast("_Format", value)
    raise ValueError(f"format must be 'csv', 'mot' or 'coco', got {value!r}")


def _check_names(value: object) -> dict[int, str]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        result: dict[int, str] = {}
        for key, name in value.items():
            if isinstance(key, bool) or not isinstance(key, Integral):
                raise ValueError(f"names keys must be whole numbers, got {key!r}")
            if key < 0:
                raise ValueError(f"names keys must be zero or more, got {key!r}")
            if not isinstance(name, str):
                raise ValueError(f"names values must be strings, got {name!r}")
            result[int(key)] = name
        return result
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        names: dict[int, str] = {}
        for key, name in enumerate(value):
            if not isinstance(name, str):
                raise ValueError(f"names values must be strings, got {name!r}")
            names[key] = name
        return names
    raise ValueError(
        f"names must be a mapping or sequence from class id to name, or None, got {value!r}"
    )


def _check_image_size(value: object) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"image_size must be (width, height), got {value!r}")
    values = tuple(value)
    if len(values) != 2:
        raise ValueError(f"image_size must be (width, height), got {value!r}")
    sizes: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, Real):
            raise ValueError(f"image_size must hold two numbers, got {value!r}")
        try:
            number = float(item)
        except OverflowError:
            raise ValueError(f"image_size must be above 0, got {value!r}") from None
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"image_size must be above 0, got {value!r}")
        sizes.append(number)
    return sizes[0], sizes[1]


def _check_video(value: object) -> tuple[dict[str, Any], int]:
    if value is None:
        return {"id": 1}, 1
    if isinstance(value, (str, os.PathLike)):
        name = os.fspath(value)
        if not isinstance(name, str):
            raise ValueError(f"video must be a name, a dict or None, got {type(value).__name__}")
        return {"id": 1, "name": name}, 1
    if not isinstance(value, Mapping):
        raise ValueError(f"video must be a name, a dict or None, got {value!r}")
    try:
        text = json.dumps(dict(value), allow_nan=False, ensure_ascii=False)
        parsed: object = json.loads(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f"video must be JSON-serializable: {error}") from None
    if not isinstance(parsed, dict):
        raise ValueError("video must be a JSON object")
    video = cast("dict[str, Any]", parsed)
    if "id" in video:
        identifier = video["id"]
        if (
            isinstance(identifier, bool)
            or not isinstance(identifier, Real)
            or not math.isfinite(float(identifier))
            or not float(identifier).is_integer()
        ):
            raise ValueError(f"video id must be a whole number, got {identifier!r}")
        video_id = int(float(identifier))
        video["id"] = video_id
    else:
        video_id = 1
        video["id"] = video_id
    return video, video_id


def _positional(text: str) -> str:
    if "e" not in text and "E" not in text:
        return text
    mantissa, exponent_text = text.lower().split("e", 1)
    exponent = int(exponent_text)
    sign = ""
    if mantissa.startswith("-"):
        sign = "-"
        mantissa = mantissa[1:]
    elif mantissa.startswith("+"):
        mantissa = mantissa[1:]
    whole, _, frac = mantissa.partition(".")
    digits = whole + frac
    point = len(whole) + exponent
    if point <= 0:
        body = "0." + "0" * (-point) + digits
    elif point >= len(digits):
        body = digits + "0" * (point - len(digits))
    else:
        body = digits[:point] + "." + digits[point:]
    return sign + body


def _f32_list(values: npt.NDArray[Any]) -> list[str]:
    strings = np.asarray(values, dtype=np.float32).astype(str).tolist()
    return [_positional(text) if "e" in text or "E" in text else text for text in strings]


def _f32_rows(values: npt.NDArray[Any]) -> list[list[str]]:
    rows = np.asarray(values, dtype=np.float32).astype(str).tolist()
    return [
        [_positional(text) if "e" in text or "E" in text else text for text in row] for row in rows
    ]


def _f64(value: float) -> str:
    return _positional(repr(float(value)))


def _csv_name(name: str | None) -> str:
    if not name:
        return ""
    if name[0] in "=+-@\t\r":
        return "'" + name
    return name


def _whole_array(value: object, name: str, frame: int) -> npt.NDArray[np.int64]:
    try:
        array = np.asarray(value)
    except ValueError as error:
        raise ValueError(
            f"frame {frame}: {name} must be an array of whole numbers, got {value!r}"
        ) from error
    if array.dtype.kind not in "iuf":
        raise ValueError(f"frame {frame}: {name} must hold whole numbers, got dtype {array.dtype}")
    if array.ndim != 1:
        raise ValueError(f"frame {frame}: {name} must be 1D, got shape {array.shape}")
    if array.size and array.dtype.kind == "f":
        if not np.isfinite(array).all():
            raise ValueError(f"frame {frame}: {name} must be finite")
        if not np.equal(array, np.trunc(array)).all():
            raise ValueError(f"frame {frame}: {name} must be whole numbers")
    if array.size:
        try:
            low = int(array.min())
            high = int(array.max())
        except (OverflowError, ValueError):
            raise ValueError(f"frame {frame}: {name} must fit in int64") from None
        if low < int(np.iinfo(np.int64).min) or high > int(np.iinfo(np.int64).max):
            raise ValueError(f"frame {frame}: {name} must fit in int64")
    return np.array(array, dtype=np.int64, order="C", copy=True)


def _boxes_array(value: object, frame: int) -> npt.NDArray[np.float32]:
    try:
        array = np.asarray(value)
    except ValueError as error:
        raise ValueError(
            f"frame {frame}: boxes must have shape [N, 4] or [N, 5], got {value!r}"
        ) from error
    if array.dtype.kind not in "fiu":
        raise ValueError(f"frame {frame}: boxes must hold numbers, got dtype {array.dtype}")
    if array.ndim != 2 or array.shape[1] not in (4, 5):
        raise ValueError(
            f"frame {frame}: boxes must have shape [N, 4] or [N, 5], got {array.shape}"
        )
    with np.errstate(over="ignore", invalid="ignore"):
        checked = np.array(array, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(checked).all():
        raise ValueError(f"frame {frame}: boxes must be finite")
    if checked.shape[1] == 4:
        bad = (checked[:, 2] < checked[:, 0]) | (checked[:, 3] < checked[:, 1])
        if bad.any():
            row = int(np.argmax(bad))
            raise ValueError(
                f"frame {frame}: boxes[{row}] has x2 < x1 or y2 < y1: {checked[row].tolist()}"
            )
    else:
        bad = (checked[:, 2] < 0) | (checked[:, 3] < 0)
        if bad.any():
            row = int(np.argmax(bad))
            raise ValueError(
                f"frame {frame}: boxes[{row}] has negative width or height: {checked[row].tolist()}"
            )
    return checked


def _scores_array(value: object, frame: int) -> npt.NDArray[np.float32]:
    try:
        array = np.asarray(value)
    except ValueError as error:
        raise ValueError(f"frame {frame}: scores must be finite numbers, got {value!r}") from error
    if array.dtype.kind not in "fiu":
        raise ValueError(f"frame {frame}: scores must hold numbers, got dtype {array.dtype}")
    if array.ndim != 1:
        raise ValueError(f"frame {frame}: scores must be 1D, got shape {array.shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        checked = np.array(array, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(checked).all():
        raise ValueError(f"frame {frame}: scores must be finite")
    return checked


def _oriented_geometry(
    boxes: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    cx = boxes[:, 0].astype(np.float64)
    cy = boxes[:, 1].astype(np.float64)
    width = boxes[:, 2].astype(np.float64)
    height = boxes[:, 3].astype(np.float64)
    angle = boxes[:, 4].astype(np.float64)
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    ux, uy = cos_a, -sin_a
    vx, vy = sin_a, cos_a
    signs_x = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
    signs_y = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
    half_w = width / 2
    half_h = height / 2
    xs = (
        cx[:, None]
        + (half_w * ux)[:, None] * signs_x[None, :]
        + (half_h * vx)[:, None] * signs_y[None, :]
    )
    ys = (
        cy[:, None]
        + (half_w * uy)[:, None] * signs_x[None, :]
        + (half_h * vy)[:, None] * signs_y[None, :]
    )
    corners64 = np.stack([xs, ys], axis=2)
    with np.errstate(over="ignore", invalid="ignore"):
        corners = corners64.astype(np.float32)
    min_x = np.min(corners[:, :, 0], axis=1)
    max_x = np.max(corners[:, :, 0], axis=1)
    min_y = np.min(corners[:, :, 1], axis=1)
    max_y = np.max(corners[:, :, 1], axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        bbox = np.stack([min_x, min_y, max_x - min_x, max_y - min_y], axis=1)
    return corners, bbox.astype(np.float32)


class TrackWriter:
    """Write tracked frames to a CSV, MOTChallenge or COCO file.

    Every track returned by the tracker is written, including tentative and
    lost tracks. Call `append` once per frame, in order, also for frames with no
    tracks. The first frame is number 1.

    Args:
        path: output file. With ``format=None``, ``.csv`` picks CSV, ``.txt``
            picks MOT and ``.json`` picks COCO.
        format: ``"csv"``, ``"mot"``, ``"coco"`` or ``None``.
        names: mapping or sequence from class id to name, or ``None``.
        image_size: ``(width, height)`` in pixels; required for COCO.
        video: a name or dict for COCO's one video entry, or ``None``.
        overwrite: overwrite an existing ``path`` when ``True``.

    Raises:
        ValueError: an argument is not allowed, or the format cannot be picked.
        FileExistsError: ``path`` exists and ``overwrite`` is false.
        OSError: the temporary file cannot be created.
    """

    def __init__(
        self,
        path: _PATH,
        *,
        format: str | None = None,  # noqa: A002
        names: Mapping[int, str] | Sequence[str] | None = None,
        image_size: tuple[float, float] | None = None,
        video: str | os.PathLike[str] | Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> None:
        """Check the arguments and create a temporary file beside ``path``."""
        self._path = Path(_path_text(path))
        self._format = _check_format(format, self._path)
        self._names = _check_names(names)
        self._image_size = _check_image_size(image_size)
        self._video, self._video_id = _check_video(video)
        if not isinstance(overwrite, bool):
            raise ValueError(f"overwrite must be True or False, got {overwrite!r}")
        self._overwrite = overwrite
        if self._format == "coco" and self._image_size is None:
            raise ValueError("image_size is required for COCO")
        if self._path.is_dir():
            raise IsADirectoryError(f"path is a folder: {self._path}")
        if self._path.exists() and not self._overwrite:
            raise FileExistsError(
                f"path already exists: {self._path}; pass overwrite=True to overwrite"
            )
        temp_path = create_temp(self._path)
        self._temp_path: Path | None = temp_path
        try:
            self._file: TextIO = temp_path.open(
                "w", encoding="utf-8", newline="" if self._format == "csv" else "\n"
            )
        except BaseException:
            with contextlib.suppress(OSError):
                temp_path.unlink(missing_ok=True)
            self._temp_path = None
            raise
        self._finished = False
        self._published = False
        self._discarded = False
        self._frames = 0
        self._geometry: _Geometry | None = None
        self._uses_time: bool | None = None
        self._last_time: float | None = None
        self._header_written = False
        self._csv_writer = (
            csv.writer(self._file, lineterminator="\n") if self._format == "csv" else None
        )
        self._ann_count = 0
        self._ann_capacity = 0
        self._ann_box_columns = 0
        self._ann_box = np.empty((0, 4), dtype=np.float32)
        self._ann_score = np.empty(0, dtype=np.float32)
        self._ann_track = np.empty(0, dtype=np.int64)
        self._ann_class = np.empty(0, dtype=np.int32)
        self._ann_image = np.empty(0, dtype=np.int64)
        self._frame_capacity = _COCO_FRAME_CAPACITY
        self._frame_times = np.empty(self._frame_capacity, dtype=np.float64)
        self._seen_classes: set[int] = set()

    def __enter__(self) -> TrackWriter:
        """Return this writer."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close on success, or discard when the block raised."""
        if exc_type is None:
            self.close()
        else:
            self.discard()

    def _check_time(self, time: object, frame: int) -> float | None:
        if time is None:
            if self._uses_time is True:
                raise ValueError(f"frame {frame}: time is required on every frame or on none")
            return None
        if self._uses_time is False:
            raise ValueError(
                f"frame {frame}: time must be omitted on every frame or given on every one"
            )
        if isinstance(time, bool) or not isinstance(time, Real):
            raise ValueError(f"frame {frame}: time must be a number of seconds, got {time!r}")
        try:
            seconds = float(time)
        except OverflowError:
            raise ValueError(f"frame {frame}: time must be finite, got {time!r}") from None
        if not math.isfinite(seconds):
            raise ValueError(f"frame {frame}: time must be finite, got {time!r}")
        if self._last_time is not None and seconds <= self._last_time:
            raise ValueError(
                f"frame {frame}: time must increase, got {seconds!r} after {self._last_time!r}"
            )
        return seconds

    def _validated_tracks(
        self, tracks: object, frame: int
    ) -> tuple[
        npt.NDArray[np.int64],
        npt.NDArray[np.float32],
        npt.NDArray[np.float32],
        npt.NDArray[np.int32],
        npt.NDArray[np.int64],
    ]:
        if not isinstance(tracks, Tracks):
            raise ValueError(
                f"frame {frame}: tracks must be a Tracks object, got {type(tracks).__name__}"
            )
        ids = _whole_array(tracks.ids, "ids", frame)
        boxes = _boxes_array(tracks.boxes, frame)
        scores = _scores_array(tracks.scores, frame)
        classes64 = _whole_array(tracks.class_ids, "class_ids", frame)
        states = _whole_array(tracks.states, "states", frame)
        count = ids.shape[0]
        if boxes.shape[0] != count:
            raise ValueError(
                f"frame {frame}: ids has {count} values and boxes has {boxes.shape[0]} rows"
            )
        if scores.shape[0] != count:
            raise ValueError(
                f"frame {frame}: ids has {count} values and scores has {scores.shape[0]} values"
            )
        if classes64.shape[0] != count:
            raise ValueError(
                f"frame {frame}: ids has {count} values and class_ids has "
                f"{classes64.shape[0]} values"
            )
        if states.shape[0] != count:
            raise ValueError(
                f"frame {frame}: ids has {count} values and states has {states.shape[0]} values"
            )
        if count:
            low = int(np.iinfo(np.int32).min)
            high = int(np.iinfo(np.int32).max)
            if int(np.min(classes64)) < low or int(np.max(classes64)) > high:
                raise ValueError(f"frame {frame}: class_ids must fit in int32")
            if int(np.min(states)) < 0 or int(np.max(states)) > 2:
                raise ValueError(f"frame {frame}: states must be 0, 1 or 2")
            seen: set[int] = set()
            for track_id in ids.tolist():
                if track_id in seen:
                    raise ValueError(f"frame {frame}: ids has duplicate id {track_id}")
                seen.add(track_id)
        return ids, boxes, scores, classes64.astype(np.int32), states

    def _ensure_coco_annotations(self, needed: int, columns: int) -> None:
        if needed <= self._ann_capacity and (needed == 0 or self._ann_box_columns == columns):
            return
        new_capacity = max(_COCO_DEFAULT_CAPACITY, self._ann_capacity * 2)
        while new_capacity < needed:
            new_capacity *= 2
        old_count = self._ann_count
        new_box = np.empty((new_capacity, columns), dtype=np.float32)
        new_score = np.empty(new_capacity, dtype=np.float32)
        new_track = np.empty(new_capacity, dtype=np.int64)
        new_class = np.empty(new_capacity, dtype=np.int32)
        new_image = np.empty(new_capacity, dtype=np.int64)
        if old_count:
            new_box[:old_count] = self._ann_box[:old_count]
            new_score[:old_count] = self._ann_score[:old_count]
            new_track[:old_count] = self._ann_track[:old_count]
            new_class[:old_count] = self._ann_class[:old_count]
            new_image[:old_count] = self._ann_image[:old_count]
        self._ann_box = new_box
        self._ann_score = new_score
        self._ann_track = new_track
        self._ann_class = new_class
        self._ann_image = new_image
        self._ann_capacity = new_capacity
        self._ann_box_columns = columns

    def _ensure_coco_frames(self, needed: int) -> None:
        if needed <= self._frame_capacity:
            return
        new_capacity = self._frame_capacity * 2
        while new_capacity < needed:
            new_capacity *= 2
        new_times = np.empty(new_capacity, dtype=np.float64)
        if self._frames:
            new_times[: self._frames] = self._frame_times[: self._frames]
        self._frame_times = new_times
        self._frame_capacity = new_capacity

    def append(self, tracks: object, *, time: object = None) -> None:
        """Write one frame of tracks.

        Args:
            tracks: the frame's `Tracks` object.
            time: frame time in seconds, on every frame or on none, finite and
                increasing.

        Raises:
            ValueError: a bad frame, box, time, geometry or closed writer.
        """
        if self._finished:
            raise ValueError("cannot append to a closed TrackWriter")
        frame = self._frames + 1
        ids, boxes, scores, classes, states = self._validated_tracks(tracks, frame)
        geometry: _Geometry = "oriented" if boxes.shape[1] == 5 else "axis_aligned"
        if self._geometry is not None and geometry != self._geometry:
            expected = 5 if self._geometry == "oriented" else 4
            raise ValueError(
                f"frame {frame}: boxes have {boxes.shape[1]} columns but earlier frames had "
                f"{expected}"
            )
        if self._format == "mot" and geometry == "oriented":
            raise ValueError(
                f"frame {frame}: MOT export needs axis-aligned boxes, got rotated boxes"
            )
        seconds = self._check_time(time, frame)
        count = ids.shape[0]

        if self._format == "csv":
            self._append_csv(frame, seconds, ids, boxes, scores, classes, states, geometry)
        elif self._format == "mot":
            self._append_mot(frame, ids, boxes, scores, geometry)
        else:
            self._append_coco(frame, seconds, ids, boxes, scores, classes, geometry)
        self._frames += 1
        self._geometry = geometry
        if self._uses_time is None:
            self._uses_time = seconds is not None
        if seconds is not None:
            self._last_time = seconds
        if self._format == "coco" and count:
            self._seen_classes.update(int(value) for value in classes.tolist())

    def _append_csv(  # noqa: PLR0917
        self,
        frame: int,
        seconds: float | None,
        ids: npt.NDArray[np.int64],
        boxes: npt.NDArray[np.float32],
        scores: npt.NDArray[np.float32],
        classes: npt.NDArray[np.int32],
        states: npt.NDArray[np.int64],
        geometry: _Geometry,
    ) -> None:
        assert self._csv_writer is not None
        rows: list[list[object]] = []
        count = ids.shape[0]
        if count:
            box_rows = _f32_rows(boxes)
            score_texts = _f32_list(scores)
            id_values = ids.tolist()
            class_values = classes.tolist()
            state_values = states.tolist()
            time_text = "" if seconds is None else _f64(seconds)
            frame_text = str(frame)
            rows = [
                [
                    frame_text,
                    time_text,
                    id_values[index],
                    class_values[index],
                    _csv_name(self._names.get(class_values[index])),
                    score_texts[index],
                    *box_rows[index],
                    _STATE_NAMES[state_values[index]],
                ]
                for index in range(count)
            ]
        if not self._header_written:
            self._csv_writer.writerow(_CSV_ROTATED if geometry == "oriented" else _CSV_AXIS)
            self._header_written = True
        if rows:
            self._csv_writer.writerows(rows)

    def _append_mot(
        self,
        frame: int,
        ids: npt.NDArray[np.int64],
        boxes: npt.NDArray[np.float32],
        scores: npt.NDArray[np.float32],
        geometry: _Geometry,
    ) -> None:
        if geometry != "axis_aligned":
            raise ValueError(
                f"frame {frame}: MOT export needs axis-aligned boxes, got rotated boxes"
            )
        count = ids.shape[0]
        if not count:
            return
        numbers = np.empty((count, 5), dtype=np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            numbers[:, 0] = boxes[:, 0]
            numbers[:, 1] = boxes[:, 1]
            numbers[:, 2] = boxes[:, 2] - boxes[:, 0]
            numbers[:, 3] = boxes[:, 3] - boxes[:, 1]
            numbers[:, 4] = scores
        if not np.isfinite(numbers).all():
            raise ValueError(f"frame {frame}: boxes are too large to export as MOT")
        texts = _f32_rows(numbers)
        id_values = ids.tolist()
        lines = [
            f"{frame},{track_id},{values[0]},{values[1]},{values[2]},"
            f"{values[3]},{values[4]},-1,-1,-1"
            for track_id, values in zip(id_values, texts, strict=True)
        ]
        self._file.write("\n".join(lines) + "\n")

    def _append_coco(  # noqa: PLR0917
        self,
        frame: int,
        seconds: float | None,
        ids: npt.NDArray[np.int64],
        boxes: npt.NDArray[np.float32],
        scores: npt.NDArray[np.float32],
        classes: npt.NDArray[np.int32],
        geometry: _Geometry,
    ) -> None:
        count = ids.shape[0]
        columns = 4 if geometry == "axis_aligned" else 5
        widths: npt.NDArray[np.float32] | None = None
        heights: npt.NDArray[np.float32] | None = None
        if geometry == "axis_aligned":
            with np.errstate(over="ignore", invalid="ignore"):
                widths = boxes[:, 2] - boxes[:, 0]
                heights = boxes[:, 3] - boxes[:, 1]
                area = widths * heights
            if not (
                np.isfinite(widths).all() and np.isfinite(heights).all() and np.isfinite(area).all()
            ):
                raise ValueError(f"frame {frame}: boxes are too large to export as COCO")
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                area = boxes[:, 2] * boxes[:, 3]
            if not np.isfinite(area).all():
                raise ValueError(f"frame {frame}: boxes are too large to export as COCO")
            if count:
                largest = (
                    float(np.max(np.abs(boxes[:, :2])))
                    + float(np.max(boxes[:, 2]))
                    + float(np.max(boxes[:, 3]))
                )
                if largest >= _FLOAT32_MAX:
                    corners, bbox = _oriented_geometry(boxes)
                    if not (np.isfinite(corners).all() and np.isfinite(bbox).all()):
                        raise ValueError(f"frame {frame}: boxes are too large to export as COCO")
        start = self._ann_count
        stop = start + count
        self._ensure_coco_annotations(stop, columns)
        self._ensure_coco_frames(frame)
        if count:
            assert self._ann_box_columns == columns
            if geometry == "axis_aligned":
                assert widths is not None
                assert heights is not None
                self._ann_box[start:stop, 0] = boxes[:, 0]
                self._ann_box[start:stop, 1] = boxes[:, 1]
                self._ann_box[start:stop, 2] = widths
                self._ann_box[start:stop, 3] = heights
            else:
                self._ann_box[start:stop, :] = boxes
            self._ann_score[start:stop] = scores
            self._ann_track[start:stop] = ids
            self._ann_class[start:stop] = classes
            self._ann_image[start:stop] = frame
        if seconds is not None:
            self._frame_times[self._frames] = seconds
        self._ann_count = stop

    def _write_coco(self) -> None:  # noqa: PLR0912, PLR0915
        assert self._image_size is not None
        self._file.write('{"videos":')
        self._file.write(
            json.dumps([self._video], allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        )
        self._file.write(',"images":[')
        width = self._image_size[0]
        height = self._image_size[1]
        width_text = str(int(width)) if width.is_integer() else _f64(width)
        height_text = str(int(height)) if height.is_integer() else _f64(height)
        wrote = False
        chunk: list[str] = []
        for index in range(self._frames):
            frame_number = index + 1
            item = (
                f'{{"id":{frame_number},"video_id":{self._video_id},'
                f'"frame_id":{frame_number},"file_name":"{frame_number:06d}.jpg",'
                f'"width":{width_text},"height":{height_text}'
            )
            if self._uses_time is True:
                item += ',"time_s":' + _f64(float(self._frame_times[index]))
            item += "}"
            chunk.append(item)
            if len(chunk) >= _COCO_CHUNK_IMAGES:
                if wrote:
                    self._file.write(",")
                self._file.write(",".join(chunk))
                wrote = True
                chunk.clear()
        if chunk:
            if wrote:
                self._file.write(",")
            self._file.write(",".join(chunk))
        self._file.write('],"annotations":[')
        wrote = False
        ann_rows: list[str] = []
        for start in range(0, self._ann_count, _COCO_CHUNK_ANNOTATIONS):
            stop = min(self._ann_count, start + _COCO_CHUNK_ANNOTATIONS)
            box_slice = self._ann_box[start:stop]
            score_texts = _f32_list(self._ann_score[start:stop])
            track_values = self._ann_track[start:stop].tolist()
            class_values = self._ann_class[start:stop].tolist()
            image_values = self._ann_image[start:stop].tolist()
            with np.errstate(over="ignore", invalid="ignore"):
                area_texts = _f32_list(box_slice[:, 2] * box_slice[:, 3])
            if self._geometry == "axis_aligned":
                bbox_texts = _f32_rows(box_slice)
                for offset in range(stop - start):
                    ann_id = start + offset + 1
                    bbox = bbox_texts[offset]
                    ann_rows.append(
                        f'{{"id":{ann_id},"image_id":{image_values[offset]},'
                        f'"video_id":{self._video_id},"category_id":{class_values[offset]},'
                        f'"track_id":{track_values[offset]},'
                        f'"bbox":[{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}],'
                        f'"area":{area_texts[offset]},"score":{score_texts[offset]},"iscrowd":0}}'
                    )
            else:
                corners, bbox_array = _oriented_geometry(box_slice)
                bbox_texts = _f32_rows(bbox_array)
                corner_texts = _f32_rows(corners.reshape((stop - start, 8)))
                for offset in range(stop - start):
                    ann_id = start + offset + 1
                    bbox_text = bbox_texts[offset]
                    polygon = ",".join(corner_texts[offset])
                    ann_rows.append(
                        f'{{"id":{ann_id},"image_id":{image_values[offset]},'
                        f'"video_id":{self._video_id},"category_id":{class_values[offset]},'
                        f'"track_id":{track_values[offset]},'
                        f'"bbox":[{bbox_text[0]},{bbox_text[1]},'
                        f"{bbox_text[2]},{bbox_text[3]}],"
                        f'"segmentation":[[{polygon}]],'
                        f'"area":{area_texts[offset]},"score":{score_texts[offset]},"iscrowd":0}}'
                    )
            if ann_rows:
                if wrote:
                    self._file.write(",")
                self._file.write(",".join(ann_rows))
                wrote = True
                ann_rows.clear()
        self._file.write('],"categories":')
        category_ids = sorted(set(self._names) | self._seen_classes)
        categories = [
            {"id": class_id, "name": self._names.get(class_id, f"class {class_id}")}
            for class_id in category_ids
        ]
        self._file.write(
            json.dumps(categories, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        )
        self._file.write("}")

    def _remove_temp(self) -> None:
        if self._temp_path is not None:
            with contextlib.suppress(OSError):
                self._temp_path.unlink(missing_ok=True)
            self._temp_path = None

    def _finish(self) -> None:
        if self._finished:
            return
        try:
            if self._format == "csv" and not self._header_written:
                assert self._csv_writer is not None
                self._csv_writer.writerow(_CSV_AXIS)
                self._header_written = True
            elif self._format == "coco":
                self._write_coco()
            self._file.flush()
            self._file.close()
        except BaseException:
            with contextlib.suppress(Exception):
                self._file.close()
            self._remove_temp()
            self._finished = True
            self._discarded = True
            raise
        self._finished = True

    def _publish(self) -> None:
        if self._published:
            return
        if not self._finished or self._discarded or self._temp_path is None:
            raise RuntimeError("cannot publish a writer that is not finished")
        try:
            if not self._overwrite and self._path.exists():
                raise FileExistsError(
                    f"path already exists: {self._path}; pass overwrite=True to overwrite"
                )
            self._temp_path.replace(self._path)
        except BaseException:
            self._remove_temp()
            self._discarded = True
            raise
        self._temp_path = None
        self._published = True

    def close(self) -> None:
        """Finish the file and move the temporary file to ``path``.

        Raises:
            FileExistsError: ``path`` appeared while writing and ``overwrite``
                is false.
            OSError: the file cannot be written or moved.
        """
        if self._published or self._discarded:
            return
        self._finish()
        self._publish()

    def discard(self) -> None:
        """Close and delete the temporary file without writing ``path``."""
        if self._published or self._discarded:
            return
        with contextlib.suppress(Exception):
            self._file.close()
        self._remove_temp()
        self._finished = True
        self._discarded = True
