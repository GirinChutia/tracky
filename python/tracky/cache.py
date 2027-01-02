"""A compact, bit-exact cache of detections, embeddings, cameras and ground truth.

A `SequenceCache` stores a whole video sequence in one NumPy ``.npz`` file and
replays it through any `Tracker` without re-running detectors or ReID models.
The file holds plain numeric arrays and strict JSON metadata: it is always read
with ``allow_pickle=False``, and every array, shape and offset is checked.
"""

from __future__ import annotations

import json
import math
import operator
import os
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Never, cast

import numpy as np
import numpy.typing as npt

from tracky.config import Geometry

if TYPE_CHECKING:
    from tracky.tracker import Tracker
    from tracky.tracks import Tracks

__all__ = [
    "CacheWriter",
    "CachedFrame",
    "SequenceCache",
    "load_cache",
    "save_cache",
]

FORMAT_VERSION = 1

_PATH = str | os.PathLike[str]
_FLOAT32 = np.dtype(np.float32)
_FLOAT64 = np.dtype(np.float64)
_INT64 = np.dtype(np.int64)
_BOOL = np.dtype(np.bool_)

_REQUIRED_META = (
    "geometry",
    "fps",
    "image_size",
    "embedding_dim",
    "has_timestamps",
    "has_cameras",
    "has_embeddings",
    "has_gt",
    "num_frames",
)
_OPTIONAL_META = ("tags", "metadata")


@dataclass(frozen=True, slots=True)
class CachedFrame:
    """One cached frame, ready to pass to `Tracker.update`."""

    detections: npt.NDArray[np.float32]
    """``[N, 6]`` x1, y1, x2, y2, score, class or ``[N, 7]`` cx, cy, w, h, angle, score, class."""
    timestamp: float | None
    """Seconds, or ``None`` if the sequence has no timestamps."""
    camera: npt.NDArray[np.float64] | None
    """``[2, 3]`` camera matrix, or ``None`` if this frame has none."""
    embeddings: npt.NDArray[np.float32] | None
    """``[N, D]`` embeddings, or ``None`` if the sequence has none."""
    gt_ids: npt.NDArray[np.int64] | None
    """``[M]`` ground-truth ids, or ``None`` if the sequence has no ground truth."""
    gt_boxes: npt.NDArray[np.float32] | None
    """``[M, 4]`` or ``[M, 5]`` ground-truth boxes, or ``None`` without ground truth."""


def _check_geometry(value: object) -> Geometry:
    if value == "axis_aligned":
        return "axis_aligned"
    if value == "oriented":
        return "oriented"
    raise ValueError(f"geometry must be 'axis_aligned' or 'oriented', got {value!r}")


def _check_fps(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"fps must be a number above 0, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"fps must be a finite number above 0, got {value!r}") from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"fps must be a finite number above 0, got {value!r}")
    return number


def _check_image_size(value: object) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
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


def _check_metadata(value: object) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"metadata must be a dict, got {type(value).__name__}")
    try:
        text = json.dumps(dict(value), allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"metadata must be JSON-serializable: {error}") from None
    parsed: object = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("metadata must be a JSON object")
    return cast("dict[str, Any]", parsed)


def _frame_detections(
    value: npt.ArrayLike, width: int, geometry: Geometry, frame: int
) -> npt.NDArray[np.float32]:
    try:
        array = np.asarray(value)
    except ValueError as error:
        raise ValueError(
            f"frame {frame}: detections must be an array with [N, {width}], got {value!r}"
        ) from error
    if array.dtype.kind not in "fiu":
        raise ValueError(f"frame {frame}: detections must hold numbers, got dtype {array.dtype}")
    if array.shape == (0,):
        array = array.reshape(0, width)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(
            f"frame {frame}: detections must have shape [N, {width}] for {geometry} geometry, "
            f"got {array.shape}"
        )
    with np.errstate(over="ignore"):
        checked = np.array(array, dtype=_FLOAT32, order="C", copy=True)
    if not np.isfinite(checked).all():
        raise ValueError(f"frame {frame}: detections must be finite")
    return checked


def _frame_camera(value: npt.ArrayLike | None, frame: int) -> npt.NDArray[np.float64] | None:
    if value is None:
        return None
    try:
        array = np.asarray(value)
    except ValueError as error:
        raise ValueError(
            f"frame {frame}: camera must be a [2, 3] array of numbers, got {value!r}"
        ) from error
    if array.dtype.kind not in "fiu":
        raise ValueError(f"frame {frame}: camera must hold numbers, got dtype {array.dtype}")
    if array.shape != (2, 3):
        raise ValueError(f"frame {frame}: camera must have shape [2, 3], got {array.shape}")
    with np.errstate(over="ignore"):
        checked = np.array(array, dtype=_FLOAT64, order="C", copy=True)
    if not np.isfinite(checked).all():
        raise ValueError(f"frame {frame}: camera must be finite")
    return checked


def _frame_embeddings(
    value: npt.ArrayLike | None, rows: int, width: int | None, frame: int
) -> tuple[npt.NDArray[np.float32], int] | None:
    if value is None:
        return None
    try:
        array = np.asarray(value)
    except ValueError as error:
        raise ValueError(
            f"frame {frame}: embeddings must be an array with [N, D] and {rows} rows, got {value!r}"
        ) from error
    if array.dtype.kind not in "fiu":
        raise ValueError(f"frame {frame}: embeddings must hold numbers, got dtype {array.dtype}")
    if array.shape == (0,) and rows == 0:
        if width is None:
            return None
        array = array.reshape(0, width)
    if array.ndim != 2 or array.shape[0] != rows:
        raise ValueError(
            f"frame {frame}: embeddings must be [N, D] with one row per detection, "
            f"N = {rows}, got shape {array.shape}"
        )
    columns = int(array.shape[1])
    if columns < 1:
        raise ValueError(f"frame {frame}: embeddings must have at least 1 number per row")
    if width is not None and columns != width:
        raise ValueError(f"frame {frame}: embeddings width changed from {width} to {columns}")
    with np.errstate(over="ignore"):
        checked = np.array(array, dtype=_FLOAT32, order="C", copy=True)
    if not np.isfinite(checked).all():
        raise ValueError(f"frame {frame}: embeddings must be finite")
    return checked, columns


def _frame_gt(  # noqa: PLR0912
    gt_ids: npt.ArrayLike | None,
    gt_boxes: npt.ArrayLike | None,
    box_columns: int,
    frame: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]] | None:
    if gt_ids is None and gt_boxes is None:
        return None
    if gt_ids is None or gt_boxes is None:
        raise ValueError(f"frame {frame}: gt_ids and gt_boxes must be given together")
    try:
        ids_array = np.asarray(gt_ids)
    except ValueError as error:
        raise ValueError(
            f"frame {frame}: gt_ids must be a 1D array of whole numbers, got {gt_ids!r}"
        ) from error
    if ids_array.dtype.kind not in "iuf":
        raise ValueError(
            f"frame {frame}: gt_ids must hold whole numbers, got dtype {ids_array.dtype}"
        )
    if ids_array.ndim != 1:
        raise ValueError(f"frame {frame}: gt_ids must be 1D, got shape {ids_array.shape}")
    if ids_array.size and ids_array.dtype.kind == "f":
        if not np.isfinite(ids_array).all():
            raise ValueError(f"frame {frame}: gt_ids must be finite")
        if not np.equal(ids_array, np.trunc(ids_array)).all():
            raise ValueError(f"frame {frame}: gt_ids must be whole numbers")
    try:
        boxes_array = np.asarray(gt_boxes)
    except ValueError as error:
        raise ValueError(
            f"frame {frame}: gt_boxes must be an array with [M, {box_columns}], got {gt_boxes!r}"
        ) from error
    if boxes_array.dtype.kind not in "fiu":
        raise ValueError(
            f"frame {frame}: gt_boxes must hold numbers, got dtype {boxes_array.dtype}"
        )
    if boxes_array.shape == (0,):
        boxes_array = boxes_array.reshape(0, box_columns)
    if boxes_array.ndim != 2 or boxes_array.shape[1] != box_columns:
        raise ValueError(
            f"frame {frame}: gt_boxes must have shape [M, {box_columns}], got {boxes_array.shape}"
        )
    if ids_array.shape[0] != boxes_array.shape[0]:
        raise ValueError(
            f"frame {frame}: gt_ids has {ids_array.shape[0]} values and gt_boxes has "
            f"{boxes_array.shape[0]} rows"
        )
    if ids_array.size:
        low, high = np.iinfo(np.int64).min, np.iinfo(np.int64).max
        if int(ids_array.min()) < low or int(ids_array.max()) > high:
            raise ValueError(f"frame {frame}: gt_ids must fit in int64")
    with np.errstate(over="ignore"):
        boxes = np.array(boxes_array, dtype=_FLOAT32, order="C", copy=True)
    if not np.isfinite(boxes).all():
        raise ValueError(f"frame {frame}: gt_boxes must be finite")
    with np.errstate(over="ignore"):
        ids = np.array(ids_array, dtype=_INT64, order="C", copy=True)
    return ids, boxes


class CacheWriter:
    """Collects frames and builds a `SequenceCache`.

    Timestamps, ground truth and embeddings are all-or-none across the sequence:
    once a frame gives one of them, every frame must give it. Frames without a
    camera matrix may be mixed with frames that have one. An empty frame may omit
    its embeddings (it is stored as ``[0, D]`` when another frame has embeddings).

    Args:
        geometry: ``"axis_aligned"`` for ``[N, 6]`` detections, or ``"oriented"``
            for ``[N, 7]``.
        fps: frames per second above 0, or ``None``.
        image_size: ``(width, height)`` in pixels, both above 0, or ``None``.
        metadata: a JSON-serializable dict stored with the cache.

    Raises:
        ValueError: an argument is not allowed.
    """

    def __init__(
        self,
        *,
        geometry: Geometry = "axis_aligned",
        fps: float | None = None,
        image_size: tuple[float, float] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Create an empty writer."""
        self._geometry = _check_geometry(geometry)
        self._width = 7 if self._geometry == "oriented" else 6
        self._box_columns = 5 if self._geometry == "oriented" else 4
        self._fps = _check_fps(fps)
        self._image_size = _check_image_size(image_size)
        self._metadata = _check_metadata(metadata)
        self._tags: dict[str, Any] = {}
        self._frames: list[
            tuple[
                npt.NDArray[np.float32],
                float | None,
                npt.NDArray[np.float64] | None,
                npt.NDArray[np.float32] | None,
                tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]] | None,
            ]
        ] = []
        self._timestamps_present: bool | None = None
        self._gt_present: bool | None = None
        self._embedding_dim: int | None = None
        self._embeddings_present: bool | None = None

    def append(  # noqa: PLR0912
        self,
        detections: npt.ArrayLike,
        *,
        timestamp: float | None = None,
        camera: npt.ArrayLike | None = None,
        embeddings: npt.ArrayLike | None = None,
        gt_ids: npt.ArrayLike | None = None,
        gt_boxes: npt.ArrayLike | None = None,
    ) -> None:
        """Add one frame.

        Args:
            detections: ``[N, 6]`` for axis-aligned or ``[N, 7]`` for oriented.
            timestamp: seconds, or ``None``. Must be the same for every frame whether
                it is given.
            camera: ``[2, 3]`` matrix, or ``None`` for "no camera motion" on this frame.
            embeddings: ``[N, D]``, one row per detection. ``D`` must stay the same.
            gt_ids: ``[M]`` ground-truth ids.
            gt_boxes: ``[M, 4]`` or ``[M, 5]`` ground-truth boxes, with `gt_ids`.

        Raises:
            ValueError: a shape, dtype or value is not allowed, or it disagrees with
                the frames already added.
        """
        frame = len(self._frames)
        dets = _frame_detections(detections, self._width, self._geometry, frame)
        rows = int(dets.shape[0])

        timestamp_value: float | None
        if timestamp is None:
            timestamp_value = None
        else:
            raw_timestamp: object = timestamp
            if isinstance(raw_timestamp, bool) or not isinstance(raw_timestamp, Real):
                raise ValueError(f"frame {frame}: timestamp must be a number, got {timestamp!r}")
            try:
                timestamp_value = float(raw_timestamp)
            except OverflowError:
                timestamp_value = math.inf
            if not math.isfinite(timestamp_value):
                raise ValueError(f"frame {frame}: timestamp must be finite, got {timestamp!r}")
        present_time = timestamp_value is not None
        if self._timestamps_present is not None and present_time != self._timestamps_present:
            raise ValueError(
                f"frame {frame}: timestamp presence changed; every frame must have one or none may"
            )

        camera_value = _frame_camera(camera, frame)

        # An empty frame may omit embeddings even when the sequence has them.
        embeddings_value: npt.NDArray[np.float32] | None = None
        embeddings_present = self._embeddings_present
        embedding_dim = self._embedding_dim
        if embeddings is None:
            if rows > 0:
                if self._embeddings_present is True:
                    raise ValueError(
                        f"frame {frame}: embeddings are missing; earlier frames have them"
                    )
                embeddings_present = False
        else:
            checked_embeddings = _frame_embeddings(embeddings, rows, self._embedding_dim, frame)
            if checked_embeddings is not None:
                embeddings_value, columns = checked_embeddings
                if self._embeddings_present is False:
                    raise ValueError(
                        f"frame {frame}: embeddings given after frames without embeddings"
                    )
                if self._embeddings_present is True and columns != self._embedding_dim:
                    raise ValueError(
                        f"frame {frame}: embeddings width changed from "
                        f"{self._embedding_dim} to {columns}"
                    )
                embeddings_present = True
                embedding_dim = columns

        gt = _frame_gt(gt_ids, gt_boxes, self._box_columns, frame)
        present_gt = gt is not None
        if self._gt_present is not None and present_gt != self._gt_present:
            raise ValueError(
                f"frame {frame}: ground truth presence changed; every frame must have it "
                "or none may"
            )

        if self._timestamps_present is None:
            self._timestamps_present = present_time
        self._embeddings_present = embeddings_present
        self._embedding_dim = embedding_dim
        if self._gt_present is None:
            self._gt_present = present_gt
        self._frames.append((dets, timestamp_value, camera_value, embeddings_value, gt))

    def build(self) -> SequenceCache:  # noqa: PLR0912
        """Return the cache built from the frames added so far."""
        if self._embeddings_present:
            for index, record in enumerate(self._frames):
                dets, timestamp, camera, frame_embeddings, gt = record
                if frame_embeddings is None and dets.shape[0] == 0:
                    assert self._embedding_dim is not None
                    self._frames[index] = (
                        dets,
                        timestamp,
                        camera,
                        np.zeros((0, self._embedding_dim), dtype=np.float32),
                        gt,
                    )
        frames = len(self._frames)
        det_offsets = np.zeros(frames + 1, dtype=np.int64)
        for index, record in enumerate(self._frames):
            det_offsets[index + 1] = det_offsets[index] + record[0].shape[0]
        total_dets = int(det_offsets[-1])
        detections = np.zeros((total_dets, self._width), dtype=np.float32)
        for index, record in enumerate(self._frames):
            start = int(det_offsets[index])
            stop = int(det_offsets[index + 1])
            detections[start:stop] = record[0]

        timestamps = (
            np.array(
                [record[1] for record in self._frames],
                dtype=np.float64,
            )
            if self._timestamps_present
            else None
        )

        cameras: npt.NDArray[np.float64] | None = None
        camera_present: npt.NDArray[np.bool_] | None = None
        if any(record[2] is not None for record in self._frames):
            cameras = np.zeros((frames, 2, 3), dtype=np.float64)
            camera_present = np.zeros(frames, dtype=np.bool_)
            for index, record in enumerate(self._frames):
                if record[2] is not None:
                    cameras[index] = record[2]
                    camera_present[index] = True

        embeddings: npt.NDArray[np.float32] | None = None
        embedding_dim = self._embedding_dim if self._embeddings_present else None
        if embedding_dim is not None:
            embeddings = np.zeros((total_dets, embedding_dim), dtype=np.float32)
            for index, record in enumerate(self._frames):
                start = int(det_offsets[index])
                stop = int(det_offsets[index + 1])
                if record[3] is not None:
                    embeddings[start:stop] = record[3]

        gt_offsets: npt.NDArray[np.int64] | None = None
        gt_ids: npt.NDArray[np.int64] | None = None
        gt_boxes: npt.NDArray[np.float32] | None = None
        if self._gt_present:
            gt_offsets = np.zeros(frames + 1, dtype=np.int64)
            for index, record in enumerate(self._frames):
                gt = record[4]
                assert gt is not None
                gt_offsets[index + 1] = gt_offsets[index] + gt[0].shape[0]
            total_gt = int(gt_offsets[-1])
            gt_ids = np.zeros(total_gt, dtype=np.int64)
            gt_boxes = np.zeros((total_gt, self._box_columns), dtype=np.float32)
            for index, record in enumerate(self._frames):
                gt = record[4]
                assert gt is not None
                start = int(gt_offsets[index])
                stop = int(gt_offsets[index + 1])
                gt_ids[start:stop] = gt[0]
                gt_boxes[start:stop] = gt[1]

        return SequenceCache(
            geometry=self._geometry,
            fps=self._fps,
            image_size=self._image_size,
            embedding_dim=embedding_dim,
            metadata=self._metadata,
            tags=self._tags,
            det_offsets=det_offsets,
            detections=detections,
            timestamps=timestamps,
            cameras=cameras,
            camera_present=camera_present,
            embeddings=embeddings,
            gt_offsets=gt_offsets,
            gt_ids=gt_ids,
            gt_boxes=gt_boxes,
        )

    def save(self, path: _PATH, *, compressed: bool = False) -> SequenceCache:
        """Build the cache, save it, and return it.

        Args:
            path: file to write.
            compressed: ``True`` to use ``np.savez_compressed``, which is smaller
                but slower to load.

        Returns:
            The built `SequenceCache`.
        """
        cache = self.build()
        cache.save(path, compressed=compressed)
        return cache


class SequenceCache:
    """A whole cached video sequence, indexed frame by frame.

    Use `CacheWriter` to build one and `load` or `load_cache` to read one from
    a file.
    """

    __slots__ = (
        "_camera_present",
        "_cameras",
        "_det_offsets",
        "_detections",
        "_embedding_dim",
        "_embeddings",
        "_fps",
        "_geometry",
        "_gt_boxes",
        "_gt_ids",
        "_gt_offsets",
        "_image_size",
        "_metadata",
        "_tags",
        "_timestamps",
        "_width",
    )

    def __init__(
        self,
        *,
        geometry: Geometry,
        fps: float | None,
        image_size: tuple[float, float] | None,
        embedding_dim: int | None,
        metadata: dict[str, Any],
        tags: dict[str, Any],
        det_offsets: npt.NDArray[np.int64],
        detections: npt.NDArray[np.float32],
        timestamps: npt.NDArray[np.float64] | None,
        cameras: npt.NDArray[np.float64] | None,
        camera_present: npt.NDArray[np.bool_] | None,
        embeddings: npt.NDArray[np.float32] | None,
        gt_offsets: npt.NDArray[np.int64] | None,
        gt_ids: npt.NDArray[np.int64] | None,
        gt_boxes: npt.NDArray[np.float32] | None,
    ) -> None:
        """Wrap already validated packed arrays. Use `CacheWriter` or `load`."""
        self._geometry = geometry
        self._width = 7 if geometry == "oriented" else 6
        self._fps = fps
        self._image_size = image_size
        self._embedding_dim = embedding_dim
        self._metadata = metadata
        self._tags = tags
        self._det_offsets = det_offsets
        self._detections = detections
        self._timestamps = timestamps
        self._cameras = cameras
        self._camera_present = camera_present
        self._embeddings = embeddings
        self._gt_offsets = gt_offsets
        self._gt_ids = gt_ids
        self._gt_boxes = gt_boxes

    @property
    def geometry(self) -> Geometry:
        """``"axis_aligned"`` or ``"oriented"``."""
        return self._geometry

    @property
    def fps(self) -> float | None:
        """Frames per second, or ``None``."""
        return self._fps

    @property
    def image_size(self) -> tuple[float, float] | None:
        """``(width, height)`` in pixels, or ``None``."""
        return self._image_size

    @property
    def embedding_dim(self) -> int | None:
        """Width ``D`` of the embeddings, or ``None`` if there are none."""
        return self._embedding_dim

    @property
    def has_timestamps(self) -> bool:
        """Whether every frame has a timestamp."""
        return self._timestamps is not None

    @property
    def has_cameras(self) -> bool:
        """Whether any frame has a camera matrix."""
        return self._cameras is not None

    @property
    def has_embeddings(self) -> bool:
        """Whether the frames have embeddings."""
        return self._embeddings is not None

    @property
    def has_gt(self) -> bool:
        """Whether the frames have ground truth."""
        return self._gt_offsets is not None

    @property
    def metadata(self) -> dict[str, Any]:
        """The user metadata stored with the cache."""
        return dict(self._metadata)

    @property
    def tags(self) -> dict[str, Any]:
        """Optional user tags stored with the cache."""
        return dict(self._tags)

    def __len__(self) -> int:
        """Number of frames."""
        return int(self._det_offsets.shape[0] - 1)

    def __getitem__(self, index: int) -> CachedFrame:
        """The frame at ``index``, supporting negative indices."""
        position = operator.index(index)
        frames = len(self)
        if position < 0:
            position += frames
        if not 0 <= position < frames:
            raise IndexError(f"cache frame index {index} out of range for {frames} frames")
        start = int(self._det_offsets[position])
        stop = int(self._det_offsets[position + 1])
        timestamp = None if self._timestamps is None else float(self._timestamps[position])
        camera = None
        if (
            self._cameras is not None
            and self._camera_present is not None
            and bool(self._camera_present[position])
        ):
            camera = self._cameras[position]
        embeddings = None if self._embeddings is None else self._embeddings[start:stop]
        gt_ids = None
        gt_boxes = None
        if self._gt_offsets is not None:
            assert self._gt_ids is not None
            assert self._gt_boxes is not None
            gt_start = int(self._gt_offsets[position])
            gt_stop = int(self._gt_offsets[position + 1])
            gt_ids = self._gt_ids[gt_start:gt_stop]
            gt_boxes = self._gt_boxes[gt_start:gt_stop]
        return CachedFrame(
            detections=self._detections[start:stop],
            timestamp=timestamp,
            camera=camera,
            embeddings=embeddings,
            gt_ids=gt_ids,
            gt_boxes=gt_boxes,
        )

    def __iter__(self) -> Iterator[CachedFrame]:
        """Yield each frame in order."""
        for index in range(len(self)):
            yield self[index]

    def save(self, path: _PATH, *, compressed: bool = False) -> None:
        """Write the cache to a NumPy ``.npz`` file.

        Args:
            path: file to write.
            compressed: ``True`` to use ``np.savez_compressed`` instead of
                ``np.savez``.
        """
        meta: dict[str, Any] = {
            "geometry": self._geometry,
            "fps": self._fps,
            "image_size": None if self._image_size is None else list(self._image_size),
            "embedding_dim": self._embedding_dim,
            "has_timestamps": self.has_timestamps,
            "has_cameras": self.has_cameras,
            "has_embeddings": self.has_embeddings,
            "has_gt": self.has_gt,
            "num_frames": len(self),
            "metadata": self._metadata,
        }
        if self._tags:
            meta["tags"] = self._tags
        text = json.dumps(meta, allow_nan=False, separators=(",", ":"), ensure_ascii=False)
        arrays: dict[str, npt.NDArray[Any]] = {
            "format_version": np.array(FORMAT_VERSION, dtype=np.int64),
            "meta": np.array(text),
            "det_offsets": self._det_offsets,
            "detections": self._detections,
        }
        if self._timestamps is not None:
            arrays["timestamps"] = self._timestamps
        if self._cameras is not None:
            assert self._camera_present is not None
            arrays["cameras"] = self._cameras
            arrays["camera_present"] = self._camera_present
        if self._embeddings is not None:
            arrays["embeddings"] = self._embeddings
        if self._gt_offsets is not None:
            assert self._gt_ids is not None
            assert self._gt_boxes is not None
            arrays["gt_offsets"] = self._gt_offsets
            arrays["gt_ids"] = self._gt_ids
            arrays["gt_boxes"] = self._gt_boxes
        saver: Callable[..., None] = np.savez_compressed if compressed else np.savez
        with Path(path).open("wb") as handle:
            saver(handle, **arrays)

    @classmethod
    def load(cls, path: _PATH) -> SequenceCache:
        """Read and strictly validate a cache saved by `save`.

        Raises:
            ValueError: the file is not a valid cache, is corrupt, or has an
                unsupported format version.
            FileNotFoundError: the file does not exist.
        """
        try:
            with Path(path).open("rb") as handle:
                data = np.load(handle, allow_pickle=False)
                # `np.load` returns a plain array for an .npy file.
                if not isinstance(data, np.lib.npyio.NpzFile):
                    raise ValueError("not an .npz archive")
                with data:
                    raw = {name: np.asarray(data[name]) for name in data.files}
        except FileNotFoundError:
            raise
        except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile) as error:
            raise ValueError(f"cannot read cache {str(path)!r}: {error}") from None
        return _from_arrays(raw)

    def replay(self, tracker: Tracker) -> list[Tracks]:
        """Run every frame through `tracker` and return the `Tracks` of each frame.

        Timestamps, camera matrices and embeddings are passed when the cache has
        them. The result is identical to calling `Tracker.update` frame by frame.

        Args:
            tracker: the tracker to replay the sequence through.

        Returns:
            One `Tracks` per cached frame, in order.
        """
        return [
            tracker.update(
                frame.detections,
                timestamp=frame.timestamp,
                camera=frame.camera,
                embeddings=frame.embeddings,
            )
            for frame in self
        ]

    def ground_truth(self) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]]:
        """Ground truth as ``(ids, boxes)`` pairs, ready for `tracky.eval.evaluate`.

        Raises:
            ValueError: the cache has no ground truth.
        """
        if not self.has_gt:
            raise ValueError("cache has no ground truth")
        assert self._gt_offsets is not None
        assert self._gt_ids is not None
        assert self._gt_boxes is not None
        frames: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]] = []
        for index in range(len(self)):
            start = int(self._gt_offsets[index])
            stop = int(self._gt_offsets[index + 1])
            frames.append((self._gt_ids[start:stop], self._gt_boxes[start:stop]))
        return frames


def _never_constant(token: str) -> Never:
    raise ValueError(f"{token} is not allowed in cache metadata JSON")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for key, value in pairs:
        if key in table:
            raise ValueError(f"duplicate key {key!r} in cache metadata JSON")
        table[key] = value
    return table


def _meta_object(text: str) -> dict[str, Any]:
    try:
        parsed: object = json.loads(
            text, object_pairs_hook=_unique_object, parse_constant=_never_constant
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"cache metadata is not valid JSON: {error}") from None
    if not isinstance(parsed, dict):
        raise ValueError("cache metadata must be a JSON object")
    return cast("dict[str, Any]", parsed)


def _meta_bool(meta: Mapping[str, Any], name: str) -> bool:
    value = meta[name]
    if not isinstance(value, bool):
        raise ValueError(f"cache metadata {name} must be true or false, got {value!r}")
    return value


def _meta_embedding_dim(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(
            f"cache metadata embedding_dim must be a whole number above 0, got {value!r}"
        )
    return int(value)


def _meta_num_frames(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(
            f"cache metadata num_frames must be a whole number at least 0, got {value!r}"
        )
    return int(value)


def _meta_fps(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"cache metadata fps must be a number above 0, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(
            f"cache metadata fps must be a finite number above 0, got {value!r}"
        ) from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"cache metadata fps must be a finite number above 0, got {value!r}")
    return number


def _meta_image_size(value: object) -> tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"cache metadata image_size must be [width, height], got {value!r}")
    sizes: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, Real):
            raise ValueError(f"cache metadata image_size must hold numbers, got {value!r}")
        try:
            number = float(item)
        except OverflowError:
            raise ValueError(f"cache metadata image_size must be above 0, got {value!r}") from None
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"cache metadata image_size must be above 0, got {value!r}")
        sizes.append(number)
    return sizes[0], sizes[1]


def _meta_dict(meta: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = meta.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"cache metadata {name} must be a JSON object, got {value!r}")
    return cast("dict[str, Any]", value)


def _check_dtype(name: str, array: npt.NDArray[Any], dtype: np.dtype[Any]) -> None:
    if array.dtype != dtype:
        raise ValueError(f"cache array {name} must have dtype {dtype}, got {array.dtype}")


def _check_offsets(name: str, offsets: npt.NDArray[np.int64], frames: int, total: int) -> None:
    if offsets.ndim != 1 or offsets.shape[0] != frames + 1:
        raise ValueError(f"cache array {name} must have shape [{frames + 1}], got {offsets.shape}")
    if int(offsets[0]) != 0:
        raise ValueError(f"cache array {name} must start at 0, got {int(offsets[0])}")
    if np.any(offsets[1:] < offsets[:-1]):
        raise ValueError(f"cache array {name} must be nondecreasing")
    if int(offsets[-1]) != total:
        raise ValueError(
            f"cache array {name} ends at {int(offsets[-1])}, but the data has {total} rows"
        )


def _from_arrays(raw: Mapping[str, npt.NDArray[Any]]) -> SequenceCache:  # noqa: PLR0912, PLR0915
    if "format_version" not in raw:
        raise ValueError("cache is missing the format_version array")
    version = raw["format_version"]
    if version.dtype != _INT64 or version.shape != ():
        raise ValueError(
            "cache format_version must be a scalar int64, "
            f"got dtype {version.dtype} and shape {version.shape}"
        )
    version_number = int(version.item())
    if version_number != FORMAT_VERSION:
        raise ValueError(
            f"unsupported cache format version {version_number}; "
            f"this version of tracky reads {FORMAT_VERSION}"
        )

    if "meta" not in raw:
        raise ValueError("cache is missing the meta array")
    meta_array = raw["meta"]
    if meta_array.ndim != 0 or meta_array.dtype.kind not in "US":
        raise ValueError(
            f"cache meta must be a scalar string, got dtype {meta_array.dtype} "
            f"and shape {meta_array.shape}"
        )
    raw_meta = meta_array.item()
    if isinstance(raw_meta, bytes):
        try:
            meta_text = raw_meta.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"cache metadata is not UTF-8: {error}") from None
    else:
        meta_text = cast("str", raw_meta)
    meta = _meta_object(meta_text)

    allowed = set(_REQUIRED_META) | set(_OPTIONAL_META)
    for key in meta:
        if key not in allowed:
            raise ValueError(
                f"cache metadata has unknown field {key!r}. Allowed: {', '.join(sorted(allowed))}"
            )
    for key in _REQUIRED_META:
        if key not in meta:
            raise ValueError(f"cache metadata is missing {key!r}")

    geometry = _check_geometry(meta["geometry"])
    width = 7 if geometry == "oriented" else 6
    box_columns = 5 if geometry == "oriented" else 4
    fps = _meta_fps(meta["fps"])
    image_size = _meta_image_size(meta["image_size"])
    embedding_dim = _meta_embedding_dim(meta["embedding_dim"])
    has_timestamps = _meta_bool(meta, "has_timestamps")
    has_cameras = _meta_bool(meta, "has_cameras")
    has_embeddings = _meta_bool(meta, "has_embeddings")
    has_gt = _meta_bool(meta, "has_gt")
    num_frames = _meta_num_frames(meta["num_frames"])
    metadata = _meta_dict(meta, "metadata")
    tags = _meta_dict(meta, "tags")

    if has_embeddings and embedding_dim is None:
        raise ValueError("cache metadata has_embeddings is true but embedding_dim is null")
    if not has_embeddings and embedding_dim is not None:
        raise ValueError("cache metadata has embedding_dim but has_embeddings is false")

    expected = {"format_version", "meta", "det_offsets", "detections"}
    if has_timestamps:
        expected.add("timestamps")
    if has_cameras:
        expected.update(("cameras", "camera_present"))
    if has_embeddings:
        expected.add("embeddings")
    if has_gt:
        expected.update(("gt_offsets", "gt_ids", "gt_boxes"))
    missing = sorted(expected - set(raw))
    unexpected = sorted(set(raw) - expected)
    if missing:
        raise ValueError(f"cache is missing arrays: {', '.join(missing)}")
    if unexpected:
        raise ValueError(f"cache has unexpected arrays: {', '.join(unexpected)}")

    det_offsets = raw["det_offsets"]
    _check_dtype("det_offsets", det_offsets, _INT64)
    if det_offsets.ndim != 1 or det_offsets.shape[0] != num_frames + 1:
        raise ValueError(
            f"cache array det_offsets must have shape [{num_frames + 1}], got {det_offsets.shape}"
        )
    detections = raw["detections"]
    _check_dtype("detections", detections, _FLOAT32)
    if detections.ndim != 2 or detections.shape[1] != width:
        raise ValueError(
            f"cache detections must have shape [N, {width}] for {geometry} geometry, "
            f"got {detections.shape}"
        )
    _check_offsets("det_offsets", det_offsets, num_frames, int(detections.shape[0]))
    if not np.isfinite(detections).all():
        raise ValueError("cache detections must be finite")

    timestamps: npt.NDArray[np.float64] | None = None
    if has_timestamps:
        timestamps = raw["timestamps"]
        _check_dtype("timestamps", timestamps, _FLOAT64)
        if timestamps.shape != (num_frames,):
            raise ValueError(
                f"cache timestamps must have shape [{num_frames}], got {timestamps.shape}"
            )
        if not np.isfinite(timestamps).all():
            raise ValueError("cache timestamps must be finite")

    cameras: npt.NDArray[np.float64] | None = None
    camera_present: npt.NDArray[np.bool_] | None = None
    if has_cameras:
        cameras = raw["cameras"]
        camera_present = raw["camera_present"]
        _check_dtype("cameras", cameras, _FLOAT64)
        _check_dtype("camera_present", camera_present, _BOOL)
        if cameras.shape != (num_frames, 2, 3):
            raise ValueError(
                f"cache cameras must have shape [{num_frames}, 2, 3], got {cameras.shape}"
            )
        if camera_present.shape != (num_frames,):
            raise ValueError(
                f"cache camera_present must have shape [{num_frames}], got {camera_present.shape}"
            )
        if not camera_present.any():
            raise ValueError("cache metadata has_cameras is true but no camera matrix is present")
        if not np.isfinite(cameras).all():
            raise ValueError("cache cameras must be finite")

    embeddings: npt.NDArray[np.float32] | None = None
    if has_embeddings:
        assert embedding_dim is not None
        embeddings = raw["embeddings"]
        _check_dtype("embeddings", embeddings, _FLOAT32)
        if embeddings.ndim != 2 or embeddings.shape[1] != embedding_dim:
            raise ValueError(
                f"cache embeddings must have shape [N, {embedding_dim}], got {embeddings.shape}"
            )
        if embeddings.shape[0] != detections.shape[0]:
            raise ValueError(
                f"cache embeddings has {embeddings.shape[0]} rows but detections has "
                f"{detections.shape[0]}"
            )
        if not np.isfinite(embeddings).all():
            raise ValueError("cache embeddings must be finite")

    gt_offsets: npt.NDArray[np.int64] | None = None
    gt_ids: npt.NDArray[np.int64] | None = None
    gt_boxes: npt.NDArray[np.float32] | None = None
    if has_gt:
        gt_offsets = raw["gt_offsets"]
        gt_ids = raw["gt_ids"]
        gt_boxes = raw["gt_boxes"]
        _check_dtype("gt_offsets", gt_offsets, _INT64)
        _check_dtype("gt_ids", gt_ids, _INT64)
        _check_dtype("gt_boxes", gt_boxes, _FLOAT32)
        if gt_offsets.ndim != 1 or gt_offsets.shape[0] != num_frames + 1:
            raise ValueError(
                f"cache array gt_offsets must have shape [{num_frames + 1}], got {gt_offsets.shape}"
            )
        if gt_ids.ndim != 1:
            raise ValueError(f"cache gt_ids must be 1D, got shape {gt_ids.shape}")
        if gt_boxes.ndim != 2 or gt_boxes.shape[1] != box_columns:
            raise ValueError(
                f"cache gt_boxes must have shape [M, {box_columns}] for {geometry} geometry, "
                f"got {gt_boxes.shape}"
            )
        if gt_ids.shape[0] != gt_boxes.shape[0]:
            raise ValueError(
                f"cache gt_ids has {gt_ids.shape[0]} values but gt_boxes has "
                f"{gt_boxes.shape[0]} rows"
            )
        _check_offsets("gt_offsets", gt_offsets, num_frames, int(gt_ids.shape[0]))
        if not np.isfinite(gt_boxes).all():
            raise ValueError("cache gt_boxes must be finite")

    return SequenceCache(
        geometry=geometry,
        fps=fps,
        image_size=image_size,
        embedding_dim=embedding_dim,
        metadata=metadata,
        tags=tags,
        det_offsets=det_offsets,
        detections=detections,
        timestamps=timestamps,
        cameras=cameras,
        camera_present=camera_present,
        embeddings=embeddings,
        gt_offsets=gt_offsets,
        gt_ids=gt_ids,
        gt_boxes=gt_boxes,
    )


def save_cache(
    cache: SequenceCache | CacheWriter,
    path: _PATH,
    *,
    compressed: bool = False,
) -> None:
    """Save a `SequenceCache` (or a `CacheWriter`'s frames) to a ``.npz`` file.

    Args:
        cache: the cache or writer to save.
        path: file to write.
        compressed: ``True`` to use ``np.savez_compressed``.
    """
    if isinstance(cache, CacheWriter):
        cache.save(path, compressed=compressed)
    else:
        cache.save(path, compressed=compressed)


def load_cache(path: _PATH) -> SequenceCache:
    """Load and validate a cache saved by `SequenceCache.save` or `save_cache`.

    Args:
        path: the ``.npz`` file to read.

    Returns:
        The loaded `SequenceCache`.

    Raises:
        ValueError: the file is not a valid cache, is corrupt, or has an
            unsupported format version.
        FileNotFoundError: the file does not exist.
    """
    return SequenceCache.load(path)
