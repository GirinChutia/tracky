"""Turn detector results into the arrays `Tracker.update` takes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from tracky.config import Geometry

__all__ = ["detections"]

_MISSING = object()
_MOST_EXACT_CLASS = 2**24


def detections(
    result: object,
    *,
    geometry: Geometry = "axis_aligned",
) -> npt.NDArray[np.float32]:
    """Convert a detector result to a detection array for `Tracker.update`.

    Supports Ultralytics ``Results`` (``boxes`` or ``obb``), supervision
    ``Detections`` (including ``data["xyxyxyxy"]`` corners), mappings with
    ``"boxes"``, ``"scores"`` and ``"labels"`` (torchvision and Hugging Face),
    and a list or tuple holding exactly one such result. Results are recognised
    by their attributes; detector libraries are never imported.

    Args:
        result: one detector result for one frame.
        geometry: the tracker's geometry. ``"axis_aligned"`` gives ``[N, 6]``
            rows, and ``"oriented"`` gives ``[N, 7]`` rows.

    Returns:
        A new, C-contiguous ``float32`` array with one row per detection, in
        the result's order. Rows are never filtered, sorted or clipped.

    Raises:
        TypeError: an unsupported result type.
        ValueError: an empty list or tuple, several results in a list, a geometry
            that does not match the boxes, missing scores, or a class id above
            ``2**24``.
    """
    if geometry not in ("axis_aligned", "oriented"):
        raise ValueError(f"geometry must be 'axis_aligned' or 'oriented', got {geometry!r}")
    result = _unwrap(result)
    read = _read(result)
    if read is None:
        raise TypeError(
            f"unsupported detector result type {type(result).__name__}. Supported: Ultralytics "
            "Results, supervision Detections, torchvision or Hugging Face mappings with "
            "'boxes', 'scores' and 'labels', or a list or tuple holding one result"
        )
    kind, boxes, scores, classes = read
    if kind == "xyxy":
        return _axis_aligned(boxes, scores, classes, geometry)
    if kind == "xywhr":
        return _oriented_whr(boxes, scores, classes, geometry)
    return _oriented_corners(boxes, scores, classes, geometry)


def _unwrap(result: object) -> object:
    while isinstance(result, list | tuple):
        if not result:
            raise ValueError(
                "got no detector results; need one result per frame, and a frame without "
                "objects is still one (empty) result"
            )
        if len(result) > 1:
            raise ValueError(
                f"got {len(result)} detector results; call once per frame with one result"
            )
        result = result[0]
    return result


def _read(result: object) -> tuple[str, object, object, object | None] | None:
    boxes = getattr(result, "boxes", None)
    if boxes is not None and all(hasattr(boxes, name) for name in ("xyxy", "conf", "cls")):
        return "xyxy", boxes.xyxy, boxes.conf, boxes.cls
    obb = getattr(result, "obb", None)
    if obb is not None and all(hasattr(obb, name) for name in ("xywhr", "conf", "cls")):
        return "xywhr", obb.xywhr, obb.conf, obb.cls
    confidence = getattr(result, "confidence", _MISSING)
    class_id = getattr(result, "class_id", _MISSING)
    if confidence is not _MISSING and class_id is not _MISSING:
        data = getattr(result, "data", None)
        corners = None
        if isinstance(data, Mapping) and "xyxyxyxy" in data:
            corners = cast("Mapping[str, object]", data)["xyxyxyxy"]
        xyxy = getattr(result, "xyxy", _MISSING)
        if corners is not None or xyxy is not _MISSING:
            if corners is not None:
                return "corners", corners, confidence, class_id
            return "xyxy", xyxy, confidence, class_id
    if isinstance(result, Mapping):
        mapping = cast("Mapping[object, object]", result)
        if all(key in mapping for key in ("boxes", "scores", "labels")):
            return "xyxy", mapping["boxes"], mapping["scores"], mapping["labels"]
    return None


def _apply(value: object, method: str) -> object:
    function = getattr(value, method, None)
    if callable(function):
        return function()
    return value


def _to_numpy(value: object) -> npt.NDArray[Any]:
    function = getattr(value, "numpy", None)
    if callable(function):
        value = function()
    return np.asarray(value)


def _values(value: object, name: str) -> npt.NDArray[Any]:
    converted = _apply(value, "detach")
    converted = _apply(converted, "cpu")
    converted = _apply(converted, "float")
    array = _to_numpy(converted)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must hold numbers, got dtype {array.dtype}")
    return array


def _class_values(value: object) -> npt.NDArray[Any]:
    converted = _apply(value, "detach")
    converted = _apply(converted, "cpu")
    try:
        array = _to_numpy(converted)
    except Exception:  # a tensor that needs .float() first
        converted = _apply(converted, "float")
        array = _to_numpy(converted)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"class_ids must hold numbers, got dtype {array.dtype}")
    return array


def _matrix(value: object, name: str, columns: int) -> npt.NDArray[Any]:
    array = _values(value, name)
    if array.size == 0 and array.ndim <= 1:
        return array.reshape(0, columns)
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError(f"{name} must have shape [N, {columns}], got {array.shape}")
    return array


def _column(value: object, name: str, rows: int) -> npt.NDArray[Any]:
    if value is None:
        raise ValueError(f"{name} are needed")
    array = _values(value, name)
    if array.size == 0 and array.ndim <= 1 and rows == 0:
        return array.reshape(0)
    if array.shape != (rows,):
        raise ValueError(f"{name} must have shape [{rows}], got {array.shape}")
    return array


def _class_column(value: object | None, rows: int) -> npt.NDArray[Any]:
    if value is None:
        return np.zeros(rows, dtype=np.int64)
    array = _class_values(value)
    if array.size == 0 and array.ndim <= 1 and rows == 0:
        array = array.reshape(0)
    elif array.shape != (rows,):
        raise ValueError(f"class_ids must have shape [{rows}], got {array.shape}")
    too_large = array > _MOST_EXACT_CLASS
    if too_large.any():
        row = int(np.flatnonzero(too_large)[0])
        class_id = array[row].item()
        raise ValueError(
            f"class id {class_id} at row {row} is above 2**24 (16777216), "
            "which float32 cannot store exactly"
        )
    return array


def _corners(value: object) -> npt.NDArray[Any]:
    array = _values(value, "xyxyxyxy")
    if array.ndim == 3 and array.shape[1:] == (4, 2):
        return array
    if array.size == 0 and array.ndim <= 1:
        return array.reshape(0, 4, 2)
    raise ValueError(f"xyxyxyxy must have shape [N, 4, 2], got {array.shape}")


def _empty(geometry: Geometry) -> npt.NDArray[np.float32]:
    return np.empty((0, 7 if geometry == "oriented" else 6), dtype=np.float32)


def _axis_aligned(
    boxes: object,
    scores: object,
    classes: object | None,
    geometry: Geometry,
) -> npt.NDArray[np.float32]:
    box_array = _matrix(boxes, "boxes", 4)
    rows = len(box_array)
    if rows == 0:
        return _empty(geometry)
    if geometry == "oriented":
        raise ValueError('plain detections need an axis-aligned tracker, not geometry="oriented"')
    score_array = _column(scores, "scores", rows)
    class_array = _class_column(classes, rows)
    out = np.empty((rows, 6), dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        out[:, :4] = box_array
        out[:, 4] = score_array
        out[:, 5] = class_array
    return out


def _oriented_whr(
    boxes: object,
    scores: object,
    classes: object | None,
    geometry: Geometry,
) -> npt.NDArray[np.float32]:
    box_array = _matrix(boxes, "boxes", 5)
    rows = len(box_array)
    if rows == 0:
        return _empty(geometry)
    if geometry == "axis_aligned":
        raise ValueError('rotated detections need a tracker with geometry="oriented"')
    score_array = _column(scores, "scores", rows)
    class_array = _class_column(classes, rows)
    out = np.empty((rows, 7), dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        out[:, :4] = box_array[:, :4]
        # Ultralytics angles are clockwise; tracky's are counter-clockwise.
        out[:, 4] = -box_array[:, 4]
        out[:, 5] = score_array
        out[:, 6] = class_array
    return out


def _oriented_corners(
    boxes: object,
    scores: object,
    classes: object | None,
    geometry: Geometry,
) -> npt.NDArray[np.float32]:
    corners = _corners(boxes)
    rows = len(corners)
    if rows == 0:
        return _empty(geometry)
    if geometry == "axis_aligned":
        raise ValueError('rotated detections need a tracker with geometry="oriented"')
    score_array = _column(scores, "scores", rows)
    class_array = _class_column(classes, rows)
    points = np.asarray(corners, dtype=np.float64)
    centre = points.mean(axis=1)
    width_edge = points[:, 1] - points[:, 0]
    height_edge = points[:, 2] - points[:, 1]
    width = np.hypot(width_edge[:, 0], width_edge[:, 1])
    height = np.hypot(height_edge[:, 0], height_edge[:, 1])
    angle = np.arctan2(-width_edge[:, 1], width_edge[:, 0])
    angle = (angle + np.pi / 2) % np.pi - np.pi / 2
    out = np.empty((rows, 7), dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        out[:, 0] = centre[:, 0]
        out[:, 1] = centre[:, 1]
        out[:, 2] = width
        out[:, 3] = height
        out[:, 4] = angle
        out[:, 5] = score_array
        out[:, 6] = class_array
    return out
