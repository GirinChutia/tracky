"""HOTA, CLEAR MOT and IDF1 evaluation for tracking results.

The evaluator matches the reference TrackEval implementations of the three
metrics. Inputs are sequences of per-frame ``(ids, boxes)`` pairs, where
``boxes`` is ``[N, 4]`` ``x1, y1, x2, y2`` for axis-aligned geometry or
``[N, 5]`` ``cx, cy, w, h, angle`` for oriented geometry. For ``pred``, a
frame may also be a `Tracks` object.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real
from typing import cast

import numpy as np
import numpy.typing as npt

from tracky import _core
from tracky.config import Geometry
from tracky.tracks import Tracks

__all__ = ["EvalResult", "evaluate", "evaluate_mot", "evaluate_sequences"]

_FLOAT_FIELDS = (
    "hota",
    "deta",
    "assa",
    "loca",
    "mota",
    "motp",
    "idf1",
    "idp",
    "idr",
)
_COUNT_FIELDS = (
    "idsw",
    "fp",
    "fn",
    "tp",
    "frag",
    "mt",
    "pt",
    "ml",
    "gt_dets",
    "pred_dets",
    "gt_ids",
    "pred_ids",
)

FrameInput = tuple[npt.ArrayLike, npt.ArrayLike] | Tracks


@dataclass(frozen=True, slots=True)
class EvalResult:
    """HOTA, CLEAR MOT and IDF1 scores for one or more sequences."""

    hota: float
    """Mean HOTA over the 19 alpha thresholds ``0.05, 0.10, ..., 0.95``."""
    deta: float
    """Mean detection accuracy, DetA, over the 19 alpha thresholds."""
    assa: float
    """Mean association accuracy, AssA, over the 19 alpha thresholds."""
    loca: float
    """Mean localisation accuracy, LocA, over the 19 alpha thresholds."""
    mota: float
    """CLEAR MOTA: ``(TP - FP - IDSW) / max(1, TP + FN)``."""
    motp: float
    """CLEAR MOTP: mean IoU of matched pairs, ``sum(IoU) / max(1, TP)``."""
    idf1: float
    """Identity F1, ``IDTP / max(1, IDTP + IDFP / 2 + IDFN / 2)``."""
    idp: float
    """Identity precision, ``IDTP / max(1, IDTP + IDFP)``."""
    idr: float
    """Identity recall, ``IDTP / max(1, IDTP + IDFN)``."""
    idsw: int
    """Identity switches."""
    fp: int
    """CLEAR false positives."""
    fn: int
    """CLEAR false negatives."""
    tp: int
    """CLEAR true positives."""
    frag: int
    """Track fragmentations."""
    mt: int
    """Mostly tracked ground-truth tracks, matched in over 80% of their frames."""
    pt: int
    """Partially tracked ground-truth tracks, matched in 20% to 80% of their frames."""
    ml: int
    """Mostly lost ground-truth tracks, matched in under 20% of their frames."""
    gt_dets: int
    """Number of ground-truth detections."""
    pred_dets: int
    """Number of predicted detections."""
    gt_ids: int
    """Number of distinct ground-truth ids."""
    pred_ids: int
    """Number of distinct predicted ids."""


def _geometry(value: object) -> Geometry:
    if value == "axis_aligned":
        return "axis_aligned"
    if value == "oriented":
        return "oriented"
    raise ValueError(f"geometry must be 'axis_aligned' or 'oriented', got {value!r}")


def _threshold(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"iou_threshold must be a number between 0 and 1, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"iou_threshold must be between 0 and 1, got {value!r}")
    return number


def _ids_array(ids: npt.ArrayLike, name: str, frame: int) -> npt.NDArray[np.int64]:
    id_array = np.asarray(ids)
    if id_array.ndim != 1:
        raise ValueError(f"{name}[{frame}] ids must be 1D, got shape {id_array.shape}")
    if id_array.dtype.kind not in "iuf":
        raise ValueError(f"{name}[{frame}] ids must be whole numbers, got dtype {id_array.dtype}")
    if id_array.size:
        if id_array.dtype.kind == "f":
            if not np.isfinite(id_array).all():
                raise ValueError(f"{name}[{frame}] ids must be finite")
            if not np.equal(id_array, np.trunc(id_array)).all():
                raise ValueError(f"{name}[{frame}] ids must be whole numbers")
        low = int(np.iinfo(np.int64).min)
        high = int(np.iinfo(np.int64).max)
        if int(id_array.min()) < low or int(id_array.max()) > high:
            raise ValueError(f"{name}[{frame}] ids must fit in int64")
    checked_ids = np.array(id_array, dtype=np.int64, order="C", copy=True)
    if checked_ids.shape != (id_array.size,):
        checked_ids = checked_ids.reshape(id_array.size)
    seen: set[int] = set()
    for value in checked_ids.tolist():
        if value in seen:
            raise ValueError(f"{name}[{frame}] has duplicate id {value}")
        seen.add(value)
    return checked_ids


def _boxes_array(
    boxes: npt.ArrayLike, name: str, frame: int, geometry: Geometry
) -> npt.NDArray[np.float64]:
    coords = 4 if geometry == "axis_aligned" else 5
    box_array = np.asarray(boxes)
    if box_array.shape == (0,):
        box_array = box_array.reshape(0, coords)
    if box_array.dtype.kind not in "fiu":
        raise ValueError(f"{name}[{frame}] boxes must hold numbers, got dtype {box_array.dtype}")
    if box_array.ndim != 2 or box_array.shape[1] != coords:
        raise ValueError(
            f"{name}[{frame}] boxes must have shape [N, {coords}], got {box_array.shape}"
        )
    checked_boxes = np.array(box_array, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(checked_boxes).all():
        raise ValueError(f"{name}[{frame}] boxes must be finite")
    if geometry == "axis_aligned":
        reversed_box = (checked_boxes[:, 2] < checked_boxes[:, 0]) | (
            checked_boxes[:, 3] < checked_boxes[:, 1]
        )
        if reversed_box.any():
            row = int(np.argmax(reversed_box))
            raise ValueError(
                f"{name}[{frame}] boxes[{row}] has x2 < x1 or y2 < y1: "
                f"{checked_boxes[row].tolist()}"
            )
    else:
        negative = (checked_boxes[:, 2] < 0) | (checked_boxes[:, 3] < 0)
        if negative.any():
            row = int(np.argmax(negative))
            raise ValueError(
                f"{name}[{frame}] boxes[{row}] has negative width or height: "
                f"{checked_boxes[row].tolist()}"
            )
    return checked_boxes


def _normalize_frames(
    frames: object, name: str, geometry: Geometry
) -> tuple[list[npt.NDArray[np.int64]], list[npt.NDArray[np.float64]]]:
    if isinstance(frames, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of frames, not text")
    if not isinstance(frames, Iterable):
        raise ValueError(f"{name} must be a sequence of frames")
    ids_out: list[npt.NDArray[np.int64]] = []
    boxes_out: list[npt.NDArray[np.float64]] = []
    for frame, item in enumerate(frames):
        if isinstance(item, Tracks):
            raw_ids, raw_boxes = item.ids, item.boxes
        else:
            if isinstance(item, (str, bytes)) or not isinstance(item, Iterable):
                raise ValueError(
                    f"{name}[{frame}] must be an (ids, boxes) pair or Tracks, "
                    f"got {type(item).__name__}"
                )
            pair = tuple(item)
            if len(pair) != 2:
                raise ValueError(
                    f"{name}[{frame}] must be an (ids, boxes) pair or Tracks, "
                    f"got {type(item).__name__}"
                )
            raw_ids, raw_boxes = pair[0], pair[1]
        frame_ids = _ids_array(cast("npt.ArrayLike", raw_ids), name, frame)
        frame_boxes = _boxes_array(cast("npt.ArrayLike", raw_boxes), name, frame, geometry)
        if frame_ids.shape[0] != frame_boxes.shape[0]:
            raise ValueError(
                f"{name}[{frame}] has {frame_ids.shape[0]} ids and {frame_boxes.shape[0]} boxes"
            )
        ids_out.append(frame_ids)
        boxes_out.append(frame_boxes)
    return ids_out, boxes_out


def _result(floats: list[float], counts: list[int]) -> EvalResult:
    if len(floats) != len(_FLOAT_FIELDS) or len(counts) != len(_COUNT_FIELDS):
        raise RuntimeError("the native evaluator returned an unexpected result shape")
    return EvalResult(
        hota=float(floats[0]),
        deta=float(floats[1]),
        assa=float(floats[2]),
        loca=float(floats[3]),
        mota=float(floats[4]),
        motp=float(floats[5]),
        idf1=float(floats[6]),
        idp=float(floats[7]),
        idr=float(floats[8]),
        idsw=int(counts[0]),
        fp=int(counts[1]),
        fn=int(counts[2]),
        tp=int(counts[3]),
        frag=int(counts[4]),
        mt=int(counts[5]),
        pt=int(counts[6]),
        ml=int(counts[7]),
        gt_dets=int(counts[8]),
        pred_dets=int(counts[9]),
        gt_ids=int(counts[10]),
        pred_ids=int(counts[11]),
    )


def evaluate(
    gt: Iterable[FrameInput],
    pred: Iterable[FrameInput],
    *,
    geometry: Geometry = "axis_aligned",
    iou_threshold: float = 0.5,
) -> EvalResult:
    """Evaluate one sequence of ground-truth and predicted frames.

    Each frame is ``(ids, boxes)``; a ``pred`` frame may also be a `Tracks`
    object. Both inputs must have the same number of frames.

    Args:
        gt: Ground-truth frames, each ``(ids, boxes)``.
        pred: Predicted frames, each ``(ids, boxes)`` or a `Tracks`.
        geometry: ``"axis_aligned"`` for ``[x1, y1, x2, y2]`` boxes, or
            ``"oriented"`` for ``[cx, cy, w, h, angle]`` boxes.
        iou_threshold: Minimum IoU for CLEAR MOT and IDF1 matches, 0 to 1.
            HOTA always uses its own 19 thresholds.

    Returns:
        `EvalResult` with HOTA, CLEAR MOT and ID metrics.

    Raises:
        ValueError: malformed frames, ids, boxes, geometry or threshold.
    """
    checked_geometry = _geometry(geometry)
    threshold = _threshold(iou_threshold)
    gt_ids, gt_boxes = _normalize_frames(gt, "gt", checked_geometry)
    pred_ids, pred_boxes = _normalize_frames(pred, "pred", checked_geometry)
    if len(gt_ids) != len(pred_ids):
        raise ValueError(
            "gt and pred must have the same number of frames, "
            f"got {len(gt_ids)} and {len(pred_ids)}"
        )
    floats, counts = _core._eval(
        gt_ids, gt_boxes, pred_ids, pred_boxes, checked_geometry, threshold
    )
    return _result(floats, counts)


def evaluate_sequences(
    sequences: Iterable[tuple[Iterable[FrameInput], Iterable[FrameInput]]],
    *,
    geometry: Geometry = "axis_aligned",
    iou_threshold: float = 0.5,
) -> EvalResult:
    """Evaluate several ``(gt, pred)`` sequences and combine the results.

    Counts are summed and HOTA association and localisation are weighted by the
    sequence's HOTA true positives, matching TrackEval's combined summary.

    Args:
        sequences: An iterable of ``(gt, pred)`` pairs, each a sequence of
            frames as in `evaluate`.
        geometry: ``"axis_aligned"`` or ``"oriented"``.
        iou_threshold: Minimum IoU for CLEAR MOT and IDF1 matches, 0 to 1.

    Returns:
        The combined `EvalResult`.

    Raises:
        ValueError: a sequence or frame is malformed, or the geometry or
            threshold is not allowed.
    """
    checked_geometry = _geometry(geometry)
    threshold = _threshold(iou_threshold)
    raw_sequences: object = sequences
    if isinstance(raw_sequences, (str, bytes)) or not isinstance(raw_sequences, Iterable):
        raise ValueError("sequences must be an iterable of (gt, pred) pairs")
    items = list(raw_sequences)

    gt_ids: list[npt.NDArray[np.int64]] = []
    gt_boxes: list[npt.NDArray[np.float64]] = []
    pred_ids: list[npt.NDArray[np.int64]] = []
    pred_boxes: list[npt.NDArray[np.float64]] = []
    lengths: list[int] = []
    for index, item in enumerate(items):
        if isinstance(item, (str, bytes)) or not isinstance(item, Iterable):
            raise ValueError(f"sequences[{index}] must be a (gt, pred) pair")
        pair = tuple(item)
        if len(pair) != 2:
            raise ValueError(
                f"sequences[{index}] must be a (gt, pred) pair, got {type(item).__name__}"
            )
        seq_gt_ids, seq_gt_boxes = _normalize_frames(
            pair[0], f"sequences[{index}].gt", checked_geometry
        )
        seq_pred_ids, seq_pred_boxes = _normalize_frames(
            pair[1], f"sequences[{index}].pred", checked_geometry
        )
        if len(seq_gt_ids) != len(seq_pred_ids):
            raise ValueError(
                f"sequences[{index}] gt and pred must have the same number of frames, "
                f"got {len(seq_gt_ids)} and {len(seq_pred_ids)}"
            )
        gt_ids.extend(seq_gt_ids)
        gt_boxes.extend(seq_gt_boxes)
        pred_ids.extend(seq_pred_ids)
        pred_boxes.extend(seq_pred_boxes)
        lengths.append(len(seq_gt_ids))
    floats, counts = _core._eval_sequences(
        gt_ids, gt_boxes, pred_ids, pred_boxes, lengths, checked_geometry, threshold
    )
    return _result(floats, counts)


def _path(value: str | os.PathLike[str], name: str) -> str:
    path = os.fspath(value)
    if not isinstance(path, str):
        raise ValueError(f"{name} must be a string path, got {type(value).__name__}")
    return path


def evaluate_mot(
    gt_path: str | os.PathLike[str],
    pred_path: str | os.PathLike[str],
    *,
    iou_threshold: float = 0.5,
) -> EvalResult:
    """Evaluate two MOTChallenge text files directly in Rust.

    Each row is ``frame,id,x,y,w,h,conf,...`` (1-indexed frames,
    ``[x, y, w, h]`` boxes). Ground-truth rows in the 8-column MOT format
    follow TrackEval's pedestrian preprocessing: zero-marked and non-pedestrian
    rows are ignored, and tracker boxes matched to distractor classes are
    removed.

    Args:
        gt_path: Path to the ground-truth MOTChallenge file.
        pred_path: Path to the predicted MOTChallenge file.
        iou_threshold: Minimum IoU for CLEAR MOT and IDF1 matches, 0 to 1.

    Returns:
        `EvalResult` with HOTA, CLEAR MOT and ID metrics.

    Raises:
        FileNotFoundError: a file does not exist.
        ValueError: a file is malformed or the threshold is not allowed.
    """
    threshold = _threshold(iou_threshold)
    gt = _path(gt_path, "gt_path")
    pred = _path(pred_path, "pred_path")
    floats, counts = _core._eval_mot(gt, pred, threshold)
    return _result(floats, counts)
