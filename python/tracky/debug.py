"""Debug trace: why each match, miss and ID switch happened.

`trace` replays a sequence through a `Tracker` configured to return every
tentative, confirmed and lost track on every frame. It records one
`MatchEvent` for each track matched to a detection, one `MissEvent` for each
track that stayed alive without a detection, one `RemoveEvent` for each track
removed by the lifecycle, and, when ground truth is given, one `IdSwitch` for
every CLEAR MOT identity switch with its root cause.

The trace uses only Python and NumPy. Tracking itself runs in the native
engine unchanged; nothing is added to the normal `Tracker.update()` path.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from tracky.cache import CachedFrame, SequenceCache
from tracky.config import ClassOverride, Config, Geometry
from tracky.eval import _normalize_frames, _threshold
from tracky.tracker import Invalid, OnBadTime, Tracker
from tracky.tracks import Tracks

__all__ = [
    "FrameTrace",
    "IdSwitch",
    "MatchEvent",
    "MissEvent",
    "RemoveEvent",
    "Trace",
    "trace",
]

_STATES = ("tentative", "confirmed", "lost")
_SWITCH_REASONS = (
    "track_removed_before_reappear",
    "stolen_by_lost_track",
    "stolen_by_active_track",
    "missed_and_new_track",
    "tentative_removed",
    "other",
)
_EPSILON = float(np.finfo(np.float64).eps)
_TIME_MARGIN = 1e-6


@dataclass(frozen=True, slots=True)
class MatchEvent:
    """One track matched to a detection in one frame."""

    frame: int
    """Zero-based index of the frame."""
    track_id: int
    """Id of the track that matched."""
    det_index: int
    """Row of the matching detection in this frame's input."""
    score: float
    """Score of the matching detection, 0 to 1."""
    class_id: int
    """Class of the matching detection."""
    prev_state: str | None
    """State of the track on the previous frame, or ``None`` if it just started."""
    new_state: str
    """State of the track after this frame: ``"tentative"``, ``"confirmed"`` or
    ``"lost"``."""
    was_recovery: bool
    """True when the track was ``"lost"`` on the previous frame and matched again."""


@dataclass(frozen=True, slots=True)
class MissEvent:
    """One live track that had no detection in one frame."""

    frame: int
    """Zero-based index of the frame."""
    track_id: int
    """Id of the track that missed."""
    prev_state: str
    """State of the track on the previous frame."""
    unseen_s: float
    """Seconds since the track was last matched."""
    reason: str
    """Why it missed: ``"no_detections"``, ``"below_min_similarity_or_unmatched"``
    or ``"class_mismatch"``, from whether any detection overlapped the track's last
    box and whether it had the same class."""


@dataclass(frozen=True, slots=True)
class RemoveEvent:
    """One track removed from the tracker in one frame."""

    frame: int
    """Zero-based index of the frame in which the removal was observed."""
    track_id: int
    """Id of the removed track."""
    last_state: str
    """State of the track on the frame before it was removed."""
    last_unseen_s: float
    """Seconds since the track was last matched on the frame before removal."""
    reason: str
    """``"unseen_timeout"``, ``"tentative_missed"`` or ``"evicted_or_removed"``."""


@dataclass(frozen=True, slots=True)
class IdSwitch:
    """One CLEAR MOT identity switch, with its root cause."""

    frame: int
    """Zero-based index of the frame in which the switch was observed."""
    gt_id: int
    """Ground-truth id whose match changed."""
    old_track_id: int
    """Track id matched to this ground-truth object before the switch."""
    new_track_id: int
    """Track id matched to this ground-truth object at the switch."""
    reason: str
    """Root cause: ``"track_removed_before_reappear"``,
    ``"stolen_by_lost_track"``, ``"stolen_by_active_track"``,
    ``"missed_and_new_track"``, ``"tentative_removed"`` or ``"other"``."""
    gap_frames: int
    """Number of frames between the old track's last match to this ground-truth
    object and the switch frame. Zero for consecutive-frame switches."""
    old_track_state: str
    """State of the old track before the switch: ``"removed"`` if it was already
    removed, otherwise ``"lost"``, ``"confirmed"`` or ``"tentative"``."""
    new_track_state: str
    """State of the new track before the switch frame: ``"started"`` if it did
    not exist on the previous frame, otherwise ``"lost"``, ``"confirmed"`` or
    ``"tentative"``."""
    old_iou: float
    """IoU of the old track's last box with the ground-truth box at the switch."""
    new_iou: float
    """IoU of the new track's box with the ground-truth box at the switch."""
    det_score: float | None
    """Score of the detection matched to the new track, or ``None`` if it has none."""


@dataclass(frozen=True, slots=True)
class FrameTrace:
    """Everything that happened to the tracker on one frame."""

    frame: int
    """Zero-based index of the frame."""
    timestamp: float | None
    """Time passed to the tracker for this frame, in seconds, or ``None``."""
    matches: tuple[MatchEvent, ...]
    """Tracks matched to detections in this frame, in track id order."""
    misses: tuple[MissEvent, ...]
    """Live tracks without a detection in this frame, in track id order."""
    removals: tuple[RemoveEvent, ...]
    """Tracks removed in this frame, in track id order."""
    switches: tuple[IdSwitch, ...]
    """Identity switches observed in this frame, in ground-truth id order."""


@dataclass(frozen=True, slots=True)
class Trace:
    """The full debug trace of one sequence."""

    frames: tuple[FrameTrace, ...]
    """One `FrameTrace` per input frame, in order."""
    switches: tuple[IdSwitch, ...]
    """Every `IdSwitch` across the sequence, in frame order."""
    total_matches: int
    """Number of `MatchEvent` records."""
    total_misses: int
    """Number of `MissEvent` records."""
    total_starts: int
    """Number of tracks that started (matches with no previous state)."""
    total_recoveries: int
    """Number of matches that recovered a lost track."""
    total_removals: int
    """Number of `RemoveEvent` records."""

    def switches_by_reason(self) -> dict[str, int]:
        """Number of switches for each reason that occurred, in canonical order."""
        counts: dict[str, int] = {}
        for reason in _SWITCH_REASONS:
            count = sum(1 for switch in self.switches if switch.reason == reason)
            if count:
                counts[reason] = count
        extra: dict[str, int] = {}
        for switch in self.switches:
            if switch.reason not in counts and switch.reason not in _SWITCH_REASONS:
                extra[switch.reason] = extra.get(switch.reason, 0) + 1
        counts.update(extra)
        return counts

    def summary(self, max_switches: int = 10) -> str:
        """A concise, human-readable report of counts and switches.

        Args:
            max_switches: the most concrete switch lines to show.
        """
        lines = [
            f"Trace over {len(self.frames)} frames:",
            f"  total_matches: {self.total_matches}",
            f"  total_misses: {self.total_misses}",
            f"  total_starts: {self.total_starts}",
            f"  total_recoveries: {self.total_recoveries}",
            f"  total_removals: {self.total_removals}",
            f"  total_switches: {len(self.switches)}",
            "switches by reason:",
        ]
        by_reason = self.switches_by_reason()
        if by_reason:
            lines.extend(f"  {reason}: {count}" for reason, count in by_reason.items())
        else:
            lines.append("  none")
        lines.append("switches:")
        limit = max(0, int(max_switches))
        shown = self.switches[:limit]
        if shown:
            for switch in shown:
                score = "none" if switch.det_score is None else f"{switch.det_score:.3f}"
                lines.append(
                    f"  frame {switch.frame}: gt {switch.gt_id}: track {switch.old_track_id}"
                    f" -> track {switch.new_track_id} ({switch.reason}; "
                    f"old={switch.old_track_state}, new={switch.new_track_state}, "
                    f"gap={switch.gap_frames}, old_iou={switch.old_iou:.3f}, "
                    f"new_iou={switch.new_iou:.3f}, det_score={score})"
                )
            if len(self.switches) > len(shown):
                lines.append(f"  ... and {len(self.switches) - len(shown)} more")
        elif self.switches:
            lines.append(f"  ... and {len(self.switches)} more")
        else:
            lines.append("  none")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """The trace as plain dicts, lists, numbers, strings and booleans."""
        return {
            "frames": [_frame_to_dict(frame) for frame in self.frames],
            "switches": [_switch_to_dict(switch) for switch in self.switches],
            "total_matches": self.total_matches,
            "total_misses": self.total_misses,
            "total_starts": self.total_starts,
            "total_recoveries": self.total_recoveries,
            "total_removals": self.total_removals,
            "switches_by_reason": self.switches_by_reason(),
            "summary": self.summary(),
        }

    def to_json(self) -> str:
        """The trace as a JSON string, equal to ``json.dumps(trace.to_dict())``."""
        return json.dumps(self.to_dict(), allow_nan=False)


def _match_to_dict(event: MatchEvent) -> dict[str, Any]:
    """One `MatchEvent` as a plain dict."""
    return {
        "frame": event.frame,
        "track_id": event.track_id,
        "det_index": event.det_index,
        "score": event.score,
        "class_id": event.class_id,
        "prev_state": event.prev_state,
        "new_state": event.new_state,
        "was_recovery": event.was_recovery,
    }


def _miss_to_dict(event: MissEvent) -> dict[str, Any]:
    """One `MissEvent` as a plain dict."""
    return {
        "frame": event.frame,
        "track_id": event.track_id,
        "prev_state": event.prev_state,
        "unseen_s": event.unseen_s,
        "reason": event.reason,
    }


def _remove_to_dict(event: RemoveEvent) -> dict[str, Any]:
    """One `RemoveEvent` as a plain dict."""
    return {
        "frame": event.frame,
        "track_id": event.track_id,
        "last_state": event.last_state,
        "last_unseen_s": event.last_unseen_s,
        "reason": event.reason,
    }


def _switch_to_dict(switch: IdSwitch) -> dict[str, Any]:
    """One `IdSwitch` as a plain dict."""
    return {
        "frame": switch.frame,
        "gt_id": switch.gt_id,
        "old_track_id": switch.old_track_id,
        "new_track_id": switch.new_track_id,
        "reason": switch.reason,
        "gap_frames": switch.gap_frames,
        "old_track_state": switch.old_track_state,
        "new_track_state": switch.new_track_state,
        "old_iou": switch.old_iou,
        "new_iou": switch.new_iou,
        "det_score": switch.det_score,
    }


def _frame_to_dict(frame: FrameTrace) -> dict[str, Any]:
    """One `FrameTrace` as a plain dict."""
    return {
        "frame": frame.frame,
        "timestamp": frame.timestamp,
        "matches": [_match_to_dict(event) for event in frame.matches],
        "misses": [_miss_to_dict(event) for event in frame.misses],
        "removals": [_remove_to_dict(event) for event in frame.removals],
        "switches": [_switch_to_dict(switch) for switch in frame.switches],
    }


@dataclass(frozen=True, slots=True)
class _Snapshot:
    """A track as returned by one frame, kept for event extraction."""

    track_id: int
    box: npt.NDArray[np.float64]
    score: float
    class_id: int
    det_index: int
    state: str
    unseen_s: float


def _snapshots(tracks: Tracks) -> dict[int, _Snapshot]:
    """The tracks of one frame keyed by id, in id order."""
    ids = tracks.ids.tolist()
    boxes = tracks.boxes
    scores = tracks.scores.tolist()
    classes = tracks.class_ids.tolist()
    det_indices = tracks.det_index.tolist()
    states = tracks.states.tolist()
    unseen = tracks.unseen_s.tolist()
    result: dict[int, _Snapshot] = {}
    for row, track_id in enumerate(ids):
        result[int(track_id)] = _Snapshot(
            track_id=int(track_id),
            box=np.array(boxes[row], dtype=np.float64),
            score=float(scores[row]),
            class_id=int(classes[row]),
            det_index=int(det_indices[row]),
            state=_STATES[int(states[row])],
            unseen_s=float(unseen[row]),
        )
    return result


def _oriented_corners(box: npt.NDArray[np.float64]) -> list[tuple[float, float]]:
    """The four corners of an oriented ``[cx, cy, w, h, angle]`` box."""
    cx, cy, w, h, angle = (float(value) for value in box[:5])
    sin, cos = math.sin(angle), math.cos(angle)
    ux, uy = 0.5 * w * cos, -0.5 * w * sin
    vx, vy = 0.5 * h * sin, 0.5 * h * cos
    return [
        (cx - ux - vx, cy - uy - vy),
        (cx + ux - vx, cy + uy - vy),
        (cx + ux + vx, cy + uy + vy),
        (cx - ux + vx, cy - uy + vy),
    ]


def _clip_polygon(
    subject: list[tuple[float, float]], clipper: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Clip a convex polygon by another convex polygon (Sutherland-Hodgman)."""
    output = subject
    for index in range(len(clipper)):
        if not output:
            break
        start = clipper[index]
        end = clipper[(index + 1) % len(clipper)]
        ex, ey = end[0] - start[0], end[1] - start[1]
        source = output
        output = []
        previous = source[-1]
        d_prev = ex * (previous[1] - start[1]) - ey * (previous[0] - start[0])
        prev_in = d_prev >= 0.0
        for current in source:
            d_cur = ex * (current[1] - start[1]) - ey * (current[0] - start[0])
            cur_in = d_cur >= 0.0
            if prev_in != cur_in and d_prev != 0.0 and d_cur != 0.0:
                t = d_prev / (d_prev - d_cur)
                output.append(
                    (
                        previous[0] + t * (current[0] - previous[0]),
                        previous[1] + t * (current[1] - previous[1]),
                    )
                )
            if cur_in:
                output.append(current)
            previous, d_prev, prev_in = current, d_cur, cur_in
    return output


def _polygon_area(points: list[tuple[float, float]]) -> float:
    """Area of a polygon by the shoelace formula."""
    if len(points) < 3:
        return 0.0
    twice = 0.0
    for index, point in enumerate(points):
        nxt = points[(index + 1) % len(points)]
        twice += point[0] * nxt[1] - point[1] * nxt[0]
    return 0.5 * abs(twice)


def _axis_iou(box_a: npt.NDArray[np.float64], box_b: npt.NDArray[np.float64]) -> float:
    """IoU of two axis-aligned ``[x1, y1, x2, y2]`` boxes in float64."""
    width = max(0.0, float(min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])))
    height = max(0.0, float(min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])))
    intersection = width * height
    area_a = float((box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = float((box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union = area_a + area_b - intersection
    if area_a <= _EPSILON or area_b <= _EPSILON or union <= _EPSILON:
        return 0.0
    return intersection / union


def _oriented_iou(box_a: npt.NDArray[np.float64], box_b: npt.NDArray[np.float64]) -> float:
    """Exact IoU of two oriented ``[cx, cy, w, h, angle]`` boxes."""
    if np.array_equal(box_a[:5], box_b[:5]):
        return 1.0
    polygon = _clip_polygon(_oriented_corners(box_a), _oriented_corners(box_b))
    intersection = _polygon_area(polygon)
    if intersection <= 0.0:
        return 0.0
    union = float(box_a[2] * box_a[3] + box_b[2] * box_b[3] - intersection)
    if union <= 0.0:
        return 0.0
    return min(max(intersection / union, 0.0), 1.0)


def _box_iou(
    box_a: npt.NDArray[np.float64], box_b: npt.NDArray[np.float64], geometry: Geometry
) -> float:
    """IoU of two boxes in the tracker's geometry."""
    if geometry == "oriented":
        return _oriented_iou(box_a, box_b)
    return _axis_iou(box_a, box_b)


def _linear_sum_assignment_max(  # noqa: PLR0912, PLR0915
    weights: npt.NDArray[np.float64],
) -> list[tuple[int, int]]:
    """Maximum-weight assignment, matching the evaluator's solver and ties.

    This is the shortest-augmenting-path Hungarian algorithm with potentials,
    transposed when there are more rows than columns, exactly as in
    ``crates/eval/src/assign.rs``.
    """
    rows, cols = weights.shape
    if rows == 0 or cols == 0:
        return []
    values = weights.tolist()
    transposed = rows > cols
    n, m = (cols, rows) if transposed else (rows, cols)

    def value(row: int, col: int) -> float:
        r, c = (col, row) if transposed else (row, col)
        return -float(values[r][c])

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = value(i0 - 1, j - 1) - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, m + 1):
        row = p[j]
        if row == 0:
            continue
        pair = (j - 1, row - 1) if transposed else (row - 1, j - 1)
        pairs.append(pair)
    pairs.sort()
    return pairs


def _same_class(config: Config, track_class: int, det_class: float) -> bool:
    """Whether a detection of ``det_class`` may match a track of ``track_class``."""
    if not config.same_class:
        return True
    if not math.isfinite(det_class):
        return False
    det = int(det_class)
    if float(det) != float(det_class):
        return False
    if track_class == det:
        return True
    return any(track_class in group and det in group for group in config.class_groups)


def _split_detections(
    detections: npt.ArrayLike, geometry: Geometry
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Boxes and class ids from one frame's detection array."""
    coords = 5 if geometry == "oriented" else 4
    width = coords + 2
    empty_boxes = np.zeros((0, coords), dtype=np.float64)
    empty_classes = np.zeros((0,), dtype=np.float64)
    try:
        array = np.asarray(detections)
    except ValueError:
        return empty_boxes, empty_classes
    if array.size == 0:
        return empty_boxes, empty_classes
    if array.ndim != 2 or array.shape[1] != width or array.dtype.kind not in "fiu":
        return empty_boxes, empty_classes
    boxes = np.asarray(array[:, :coords], dtype=np.float64)
    classes = np.asarray(array[:, -1], dtype=np.float64)
    return boxes, classes


def _miss_reason(  # noqa: PLR0917
    last_box: npt.NDArray[np.float64],
    track_class: int,
    det_boxes: npt.NDArray[np.float64],
    det_classes: npt.NDArray[np.float64],
    geometry: Geometry,
    config: Config,
) -> str:
    """Why a live, unmatched track missed on this frame."""
    if len(det_boxes) == 0:
        return "no_detections"
    overlapping: list[int] = []
    for row in range(len(det_boxes)):
        det_box = det_boxes[row]
        if not np.isfinite(det_box).all():
            continue
        if _box_iou(last_box, det_box, geometry) > 0.0:
            overlapping.append(row)
    if not overlapping:
        return "below_min_similarity_or_unmatched"
    if any(_same_class(config, track_class, det_classes[row]) for row in overlapping):
        return "below_min_similarity_or_unmatched"
    return "class_mismatch"


def _max_unseen(
    config: Config,
    class_id: int,
    box: npt.NDArray[np.float64],
    image_size: tuple[float, float] | None,
) -> float:
    """The effective ``max_unseen_s`` (or edge value) for one track."""
    limit = config.lifecycle.max_unseen_s
    edge_limit = config.lifecycle.edge_unseen_s
    overrides = cast("tuple[tuple[int, ClassOverride], ...]", config.per_class)
    for override_class, override in overrides:
        if override_class == class_id:
            if override.max_unseen_s is not None:
                limit = override.max_unseen_s
            if override.edge_unseen_s is not None:
                edge_limit = override.edge_unseen_s
            break
    margin = config.lifecycle.edge_margin
    if margin > 0.0 and image_size is not None:
        width, height = image_size
        cx = float(box[0]) if len(box) == 5 else 0.5 * (float(box[0]) + float(box[2]))
        cy = float(box[1]) if len(box) == 5 else 0.5 * (float(box[1]) + float(box[3]))
        near = (
            cx < margin * width
            or width - cx < margin * width
            or cy < margin * height
            or height - cy < margin * height
        )
        if near:
            return edge_limit
    return limit


def _removal_reason(
    last: _Snapshot,
    *,
    current_time: float,
    previous_time: float | None,
    config: Config,
    image_size: tuple[float, float] | None,
    evicted: int,
) -> str:
    """Classify why a track disappeared from the tracker's output."""
    if last.state == "tentative":
        return "tentative_missed"
    if last.state == "lost":
        dt = 0.0 if previous_time is None else current_time - previous_time
        unseen_now = last.unseen_s + max(0.0, dt)
        limit = _max_unseen(config, last.class_id, last.box, image_size)
        timed_out = limit <= 0.0 or unseen_now > limit + _TIME_MARGIN
        if evicted > 0 and not timed_out:
            return "evicted_or_removed"
        return "unseen_timeout"
    if last.state == "confirmed":
        return "unseen_timeout"
    return "evicted_or_removed"


def _classify_switch(
    old_track_id: int,
    new_track_id: int,
    *,
    frame: int,
    prev_snapshots: dict[int, _Snapshot],
    current: dict[int, _Snapshot],
    removed_at: dict[int, int],
) -> str:
    """Name the root cause of one ID switch."""
    old_prev = prev_snapshots.get(old_track_id)
    new_prev = prev_snapshots.get(new_track_id)
    removed_frame = removed_at.get(old_track_id)
    if old_prev is None and removed_frame is not None and removed_frame < frame:
        return "track_removed_before_reappear"
    if new_prev is not None and new_prev.state == "lost":
        return "stolen_by_lost_track"
    if new_prev is not None and new_prev.state in ("confirmed", "tentative"):
        return "stolen_by_active_track"
    old_alive = old_track_id in current
    if old_alive and new_prev is None:
        return "missed_and_new_track"
    if old_prev is not None and old_prev.state == "tentative" and removed_frame == frame:
        return "tentative_removed"
    return "other"


def _clear_switches(
    *,
    frame: int,
    gt_ids: npt.NDArray[np.int64],
    gt_boxes: npt.NDArray[np.float64],
    pred_ids: list[int],
    pred_boxes: list[npt.NDArray[np.float64]],
    geometry: Geometry,
    threshold: float,
    prev_snapshots: dict[int, _Snapshot],
    current: dict[int, _Snapshot],
    removed_at: dict[int, int],
    last_boxes: dict[int, npt.NDArray[np.float64]],
    prev_tracker_id: dict[int, int],
    prev_timestep_tracker_id: dict[int, int],
    last_match_frame: dict[int, int],
) -> list[IdSwitch]:
    """CLEAR MOT matching for one frame, returning its ID switches.

    The matching follows ``crates/eval/src/clear.rs`` exactly: continuity is
    1000 plus the IoU for a GT/track pair that was matched on the previous
    frame, pairs below ``threshold`` are zeroed, and the Hungarian solver
    breaks ties like the native evaluator's solver.
    """
    gt_len, pred_len = len(gt_ids), len(pred_ids)
    if gt_len == 0 or pred_len == 0:
        return []
    scores = np.zeros((gt_len, pred_len), dtype=np.float64)
    similarities = np.zeros((gt_len, pred_len), dtype=np.float64)
    for i in range(gt_len):
        gid = int(gt_ids[i])
        previous = prev_timestep_tracker_id.get(gid)
        for j in range(pred_len):
            similarity = _box_iou(gt_boxes[i], pred_boxes[j], geometry)
            similarities[i, j] = similarity
            if similarity < threshold - _EPSILON:
                continue
            continuity = 1000.0 if previous == pred_ids[j] else 0.0
            scores[i, j] = continuity + similarity
    pairs = _linear_sum_assignment_max(scores)
    matched = [(i, j) for i, j in pairs if scores[i, j] > _EPSILON]

    switches: list[IdSwitch] = []
    for i, j in matched:
        gid = int(gt_ids[i])
        new_id = pred_ids[j]
        old_id = prev_tracker_id.get(gid)
        if old_id is None or old_id == new_id:
            continue
        old_prev = prev_snapshots.get(old_id)
        new_prev = prev_snapshots.get(new_id)
        old_state = "removed" if old_prev is None else old_prev.state
        new_state = "started" if new_prev is None else new_prev.state
        if old_id in current:
            old_box: npt.NDArray[np.float64] | None = current[old_id].box
        elif old_prev is not None:
            old_box = old_prev.box
        else:
            old_box = last_boxes.get(old_id)
        old_iou = 0.0 if old_box is None else _box_iou(gt_boxes[i], old_box, geometry)
        new_snap = current.get(new_id)
        det_score = None if new_snap is None or new_snap.det_index < 0 else float(new_snap.score)
        gap = frame - last_match_frame[gid] - 1 if gid in last_match_frame else 0
        switches.append(
            IdSwitch(
                frame=frame,
                gt_id=gid,
                old_track_id=old_id,
                new_track_id=new_id,
                reason=_classify_switch(
                    old_id,
                    new_id,
                    frame=frame,
                    prev_snapshots=prev_snapshots,
                    current=current,
                    removed_at=removed_at,
                ),
                gap_frames=max(0, gap),
                old_track_state=old_state,
                new_track_state=new_state,
                old_iou=old_iou,
                new_iou=float(similarities[i, j]),
                det_score=det_score,
            )
        )

    for i, j in matched:
        gid = int(gt_ids[i])
        prev_tracker_id[gid] = pred_ids[j]
        last_match_frame[gid] = frame
    prev_timestep_tracker_id.clear()
    for i, j in matched:
        prev_timestep_tracker_id[int(gt_ids[i])] = pred_ids[j]
    switches.sort(key=lambda switch: switch.gt_id)
    return switches


def trace(  # noqa: PLR0912, PLR0915
    config_or_preset: Config | str,
    sequence: SequenceCache | Iterable[npt.ArrayLike],
    *,
    ground_truth: Sequence[tuple[npt.ArrayLike, npt.ArrayLike]] | None = None,
    iou_threshold: float = 0.5,
    fps: float | None = None,
    image_size: tuple[float, float] | None = None,
    invalid: Invalid = "raise",
    on_bad_time: OnBadTime = "raise",
    **preset_options: Any,  # noqa: ANN401
) -> Trace:
    """Trace a sequence and explain every match, miss and ID switch.

    Args:
        config_or_preset: a `Config`, or the name of a preset.
        sequence: a `SequenceCache`, or an iterable of detection frames
            ``[N, 6]`` (axis-aligned) or ``[N, 7]`` (oriented).
        ground_truth: optional ``(ids, boxes)`` per frame, in the same order and
            number as the frames. For a `SequenceCache` with ground truth, the
            cached ground truth is used when this is ``None``.
        iou_threshold: minimum IoU for CLEAR MOT matching, 0 to 1.
        fps: frames per second for the tracker. With a cache, an explicit value
            overrides cached timestamps; without it cached timestamps are used,
            then the cache's fps, then one second per frame.
        image_size: ``(width, height)`` in pixels, needed by presets with
            ``edge_margin``. For a cache, the cached size is used when this is
            ``None``.
        invalid: ``"raise"`` or ``"drop"``, passed to `Tracker`.
        on_bad_time: ``"raise"`` or ``"skip"``, passed to `Tracker`.
        **preset_options: keyword options for a preset name.

    Returns:
        A `Trace` with one `FrameTrace` per frame and all `IdSwitch` records.

    Raises:
        ConfigError: an unknown preset or option, or an invalid config or value.
        ValueError: malformed input, a bad threshold, or ground truth with the
            wrong number of frames.
    """
    threshold = _threshold(iou_threshold)
    cache = sequence if isinstance(sequence, SequenceCache) else None

    if fps is not None:
        tracker_fps: float | None = fps
        use_timestamps = False
        use_unit_time = False
    elif cache is not None and cache.has_timestamps:
        tracker_fps = None
        use_timestamps = True
        use_unit_time = False
    elif cache is not None and cache.fps is not None:
        tracker_fps = cache.fps
        use_timestamps = False
        use_unit_time = False
    else:
        tracker_fps = None
        use_timestamps = False
        use_unit_time = True

    effective_image_size = image_size
    if effective_image_size is None and cache is not None:
        effective_image_size = cache.image_size

    tracker = Tracker(
        config_or_preset,
        fps=tracker_fps,
        invalid=invalid,
        on_bad_time=on_bad_time,
        include=("tentative", "lost"),
        image_size=effective_image_size,
        **preset_options,
    )
    geometry = tracker.config.geometry
    effective_fps = None if tracker_fps is None else float(tracker_fps)

    raw_sequence: object = sequence
    items: list[CachedFrame | npt.ArrayLike]
    if cache is not None:
        items = list(cache)
    else:
        if isinstance(raw_sequence, (str, bytes)) or not isinstance(raw_sequence, Iterable):
            raise ValueError("sequence must be a SequenceCache or an iterable of detection frames")
        items = list(raw_sequence)
    frame_count = len(items)

    gt_frames: Sequence[Any] | None
    if ground_truth is None:
        gt_frames = cache.ground_truth() if cache is not None and cache.has_gt else None
    else:
        gt_frames = list(ground_truth)
    gt_ids_by_frame: list[npt.NDArray[np.int64]] | None = None
    gt_boxes_by_frame: list[npt.NDArray[np.float64]] | None = None
    if gt_frames is not None:
        if len(gt_frames) != frame_count:
            raise ValueError(
                f"ground_truth must have one entry per frame, got {len(gt_frames)} "
                f"for {frame_count} frames"
            )
        gt_ids_by_frame, gt_boxes_by_frame = _normalize_frames(gt_frames, "gt", geometry)

    prev_snapshots: dict[int, _Snapshot] = {}
    last_boxes: dict[int, npt.NDArray[np.float64]] = {}
    last_matched_boxes: dict[int, npt.NDArray[np.float64]] = {}
    removed_at: dict[int, int] = {}
    prev_tracker_id: dict[int, int] = {}
    prev_timestep_tracker_id: dict[int, int] = {}
    last_match_frame: dict[int, int] = {}
    previous_time: float | None = None

    frame_traces: list[FrameTrace] = []
    all_switches: list[IdSwitch] = []

    for frame_index, item in enumerate(items):
        detections: npt.ArrayLike
        camera: npt.ArrayLike | None = None
        embeddings: npt.ArrayLike | None = None
        cached_timestamp: float | None = None
        if isinstance(item, CachedFrame):
            detections = item.detections
            camera = item.camera
            embeddings = item.embeddings
            cached_timestamp = item.timestamp
        else:
            detections = item

        if use_timestamps:
            frame_time = cached_timestamp
            timestamp_to_pass = cached_timestamp
        elif use_unit_time or effective_fps is None:
            frame_time = float(frame_index)
            timestamp_to_pass = float(frame_index)
        else:
            frame_time = frame_index / effective_fps
            timestamp_to_pass = None

        stats_before = tracker.stats
        update_kwargs: dict[str, Any] = {}
        if camera is not None:
            update_kwargs["camera"] = camera
        if embeddings is not None:
            update_kwargs["embeddings"] = embeddings
        tracks = tracker.update(detections, timestamp=timestamp_to_pass, **update_kwargs)
        stats_after = tracker.stats

        skipped = stats_after.skipped_frames > stats_before.skipped_frames
        if skipped:
            frame_switches: list[IdSwitch] = []
            if gt_frames is not None:
                assert gt_ids_by_frame is not None
                assert gt_boxes_by_frame is not None
                frame_switches = _clear_switches(
                    frame=frame_index,
                    gt_ids=gt_ids_by_frame[frame_index],
                    gt_boxes=gt_boxes_by_frame[frame_index],
                    pred_ids=[],
                    pred_boxes=[],
                    geometry=geometry,
                    threshold=threshold,
                    prev_snapshots=prev_snapshots,
                    current=prev_snapshots,
                    removed_at=removed_at,
                    last_boxes=last_boxes,
                    prev_tracker_id=prev_tracker_id,
                    prev_timestep_tracker_id=prev_timestep_tracker_id,
                    last_match_frame=last_match_frame,
                )
            frame_traces.append(
                FrameTrace(
                    frame=frame_index,
                    timestamp=frame_time,
                    matches=(),
                    misses=(),
                    removals=(),
                    switches=tuple(frame_switches),
                )
            )
            all_switches.extend(frame_switches)
            continue

        current = _snapshots(tracks)
        det_boxes, det_classes = _split_detections(detections, geometry)

        matches: list[MatchEvent] = []
        misses: list[MissEvent] = []
        for track_id, snap in current.items():
            if snap.det_index >= 0:
                previous = prev_snapshots.get(track_id)
                prev_state = None if previous is None else previous.state
                matches.append(
                    MatchEvent(
                        frame=frame_index,
                        track_id=track_id,
                        det_index=snap.det_index,
                        score=snap.score,
                        class_id=snap.class_id,
                        prev_state=prev_state,
                        new_state=snap.state,
                        was_recovery=prev_state == "lost",
                    )
                )
                last_matched_boxes[track_id] = snap.box
            else:
                previous = prev_snapshots.get(track_id)
                prev_state = snap.state if previous is None else previous.state
                last_box = last_matched_boxes.get(track_id)
                if last_box is None:
                    last_box = previous.box if previous is not None else snap.box
                reason = _miss_reason(
                    last_box, snap.class_id, det_boxes, det_classes, geometry, tracker.config
                )
                misses.append(
                    MissEvent(
                        frame=frame_index,
                        track_id=track_id,
                        prev_state=prev_state,
                        unseen_s=snap.unseen_s,
                        reason=reason,
                    )
                )

        removals: list[RemoveEvent] = []
        evicted = stats_after.tracks_evicted - stats_before.tracks_evicted
        for track_id in sorted(set(prev_snapshots) - set(current)):
            last = prev_snapshots[track_id]
            removal_reason = _removal_reason(
                last,
                current_time=0.0 if frame_time is None else frame_time,
                previous_time=previous_time,
                config=tracker.config,
                image_size=effective_image_size,
                evicted=evicted,
            )
            removals.append(
                RemoveEvent(
                    frame=frame_index,
                    track_id=track_id,
                    last_state=last.state,
                    last_unseen_s=last.unseen_s,
                    reason=removal_reason,
                )
            )
            removed_at[track_id] = frame_index

        pred_entries = [snap for snap in current.values() if snap.det_index >= 0]
        pred_ids = [snap.track_id for snap in pred_entries]
        pred_boxes = [snap.box for snap in pred_entries]
        frame_switches = []
        if gt_frames is not None:
            assert gt_ids_by_frame is not None
            assert gt_boxes_by_frame is not None
            frame_switches = _clear_switches(
                frame=frame_index,
                gt_ids=gt_ids_by_frame[frame_index],
                gt_boxes=gt_boxes_by_frame[frame_index],
                pred_ids=pred_ids,
                pred_boxes=pred_boxes,
                geometry=geometry,
                threshold=threshold,
                prev_snapshots=prev_snapshots,
                current=current,
                removed_at=removed_at,
                last_boxes=last_boxes,
                prev_tracker_id=prev_tracker_id,
                prev_timestep_tracker_id=prev_timestep_tracker_id,
                last_match_frame=last_match_frame,
            )

        frame_traces.append(
            FrameTrace(
                frame=frame_index,
                timestamp=frame_time,
                matches=tuple(matches),
                misses=tuple(misses),
                removals=tuple(removals),
                switches=tuple(frame_switches),
            )
        )
        all_switches.extend(frame_switches)
        for track_id, snap in current.items():
            last_boxes[track_id] = snap.box
        prev_snapshots = current
        previous_time = frame_time

    total_matches = sum(len(frame.matches) for frame in frame_traces)
    total_misses = sum(len(frame.misses) for frame in frame_traces)
    total_starts = sum(
        1 for frame in frame_traces for event in frame.matches if event.prev_state is None
    )
    total_recoveries = sum(
        1 for frame in frame_traces for event in frame.matches if event.was_recovery
    )
    total_removals = sum(len(frame.removals) for frame in frame_traces)
    return Trace(
        frames=tuple(frame_traces),
        switches=tuple(all_switches),
        total_matches=total_matches,
        total_misses=total_misses,
        total_starts=total_starts,
        total_recoveries=total_recoveries,
        total_removals=total_removals,
    )
