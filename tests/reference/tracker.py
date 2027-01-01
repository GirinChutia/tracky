"""A whole tracker, written for reading and not for speed.

`ReferenceEngine` has the constructor and methods of ``tracky._core._Engine`` and
follows the same rules, in float64. It is what the Rust engine is compared with.
The rules of the motion trackers are those of ``docs/decisions/0003-motion-trackers.md``,
those of camera motion are those of ``docs/decisions/0004-camera-motion.md``, those of
appearance are those of ``docs/decisions/0005-appearance.md``, and those of fading lost tracks
are those of ``docs/decisions/0006-tracky-preset.md``.
Each track keeps every observation and has its own full 8x8 Kalman filter, and each
stage builds its full table of similarities.

Camera motion is written with full matrix algebra: a 3 by 3 homogeneous matrix for the
camera, an 8 by 8 gain for the filter state, and ``G P G^T`` for the covariance. The
terms that the design drops are then set to zero: the covariance between x and y, which
a turn creates. Only the covariance between x and y is dropped; the rest is kept as
the algebra gives it.

Where float32 decides an outcome, it is used here too: score and similarity limits
(a score equal to a limit is not above it), the limits adapted to the number of
objects (computed in float64 from the float32 settings, then rounded to float32),
the elapsed time, and the point where a filter value counts as not finite.

It does not check the constructor's values, and it does not have the engine's
safeguard that holds a velocity variance at its lower bound against rounding.
"""

import copy
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from numpy.typing import NDArray

from reference.assignment import best_matching
from reference.geometry import (
    align_oriented,
    angle,
    bbsi_matrix,
    centre,
    height_overlap_matrix,
    iou_matrix,
    normalize_angle,
    oriented_aabb,
    oriented_bbsi_matrix,
    oriented_iou,
    oriented_iou_matrix,
)
from reference.kalman import initial_state, initial_state_5, predict, predict_5, update, update_5

FloatArray = NDArray[np.float64]

# Detection bits.
STRONG, WEAK = 1, 2
# Track state bits. The position of a bit is the state's number in the output.
TENTATIVE, CONFIRMED, LOST, REENTRY = 1, 2, 4, 8
STATE_NUMBER = {TENTATIVE: 0, CONFIRMED: 1, LOST: 2}
# Similarity terms.
IOU, SCORE, IOU_LAST_SEEN, BBSI, APPEARANCE, HEIGHT_OVERLAP = 0, 1, 2, 3, 4, 5
# Motion models.
CONSTANT_VELOCITY, AVERAGE_VELOCITY, STATIONARY = 0, 1, 2
# Preferences, as (kind, a, b, c). Each stage holds at most one of each kind.
DIRECTION, APPEARANCE_FLOOR, APPEARANCE_BONUS, CONFIDENCE = 0, 1, 2, 3
SHAPE, MAHALANOBIS = 4, 5
MAX_EMBEDDING_WIDTH = 8192
# A memory result shorter than this is taken as length 0, and e stays. A mix this short
# comes from two nearly opposite looks, so its direction is mostly rounding noise, and each
# such step can multiply earlier rounding by up to 1 / length. At 0.1 that stays small.
ZERO_LENGTH = 0.1
EMBEDDING_UNUSED = "embeddings are not used: no stage of the config uses appearance"
EMBEDDING_MISSING = "embeddings must be given: a stage of the config uses appearance"
EMBEDDING_RAGGED = "embeddings must be an array with the same number of values in every row"

MIN_SIZE = 0.01  # pixels
MAX_COORDINATE = 1e6  # pixels
MAX_CLASS = 2**24
TIME_MARGIN = 1e-6  # seconds, absorbs rounding of frame times
STALL_S = 1.0  # seconds; a shorter gap never ends a track that missed no frame
STALL_INTERVALS = 10.0  # nor does one below this many of the track's usual intervals
MAX_REPLAY_STEPS = 1000
DIRECTION_FLOOR = 1000  # a pair's value after a direction is at least its similarity over this
SMALLEST_POSITIVE = float(np.nextafter(np.float32(0), np.float32(1)))  # as the engine's floor
HIGHEST_MIN_SIMILARITY = 1 - 2**-24  # the largest float32 below 1

# Detection bits, state bits, terms, min_similarity, its step per tenfold, preferences
# as (kind, a, b, c).
Stage = tuple[
    int, int, list[tuple[int, float]], float, float, list[tuple[int, float, float, float]]
]


@dataclass
class Observation:
    """A matched detection: its box as given, its frame time, and its angle when oriented.

    For an oriented tracker, ``box`` is the unrotated centre-and-size bounds
    ``[cx - w/2, cy - h/2, cx + w/2, cy + h/2]`` and ``angle`` is in ``[-pi/2, pi/2)``.
    """

    box: FloatArray
    time: float
    angle: float = 0.0


@dataclass
class Limits:
    """The limits of one frame, adapted to its number of objects."""

    strong: float
    new_track: float
    min_similarity: list[float]  # one per stage
    tenfolds: float = 0.0


ClassOverrideTuple = tuple[
    int,
    float | None,
    float | None,
    float | None,
    int | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
]


@dataclass
class Track:
    """One track. ``x`` is ``[cx, cy, w, h]`` and their velocities.

    ``observations[k]`` is ``o[k]``: the latest first. ``p`` is the Kalman covariance,
    and ``filter_at_last`` the filter as it was right after ``o[0]``.
    """

    id: int
    x: FloatArray
    p: FloatArray
    state: int
    score: float
    class_id: int
    det_index: int
    hits: int
    start_time: float
    last_seen: float
    observations: list[Observation]
    filter_at_last: tuple[FloatArray, FloatArray]
    misses: int = 0  # tracked frames since o[0]
    vector: FloatArray | None = None  # the appearance memory e: unit length, or None
    last_embedded: float = 0.0  # time its memory was last set or mixed
    oriented: bool = False
    away: bool = False  # carried out of view by a panning camera, kept for re-entry

    def box(self) -> FloatArray:
        """``[x1, y1, x2, y2]``."""
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def box5(self) -> FloatArray:
        """``[cx, cy, w, h, angle]`` for an oriented track, with normalized angle."""
        cx, cy, w, h, angle = self.x[:5]
        return np.array([cx, cy, w, h, normalize_angle(angle)], dtype=np.float64)


def centre_size(box: FloatArray) -> FloatArray:
    """``[x1, y1, x2, y2]`` as ``[cx, cy, w, h]``."""
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])


def box_iou32(a: FloatArray, b: FloatArray) -> float:
    """Intersection over union in float32, as the engine computes Track-Aware Initialization."""
    ax1, ay1, ax2, ay2 = (np.float32(v) for v in a)
    bx1, by1, bx2, by2 = (np.float32(v) for v in b)
    width = np.float32((ax2 if ax2 < bx2 else bx2) - (ax1 if ax1 > bx1 else bx1))
    height = np.float32((ay2 if ay2 < by2 else by2) - (ay1 if ay1 > by1 else by1))
    if width <= 0.0 or height <= 0.0:
        return 0.0
    intersection = np.float32(width * height)
    area_a = np.float32(np.float32(ax2 - ax1) * np.float32(ay2 - ay1))
    area_b = np.float32(np.float32(bx2 - bx1) * np.float32(by2 - by1))
    return float(np.float32(intersection / np.float32(np.float32(area_a + area_b) - intersection)))


def track_box32(track: "Track") -> FloatArray:
    """A track's current box ``[x1, y1, x2, y2]`` in float32, as the engine keeps it."""
    cx, cy, w, h = (np.float32(v) for v in track.x[:4])
    half_w = np.float32(np.float32(0.5) * w)
    half_h = np.float32(np.float32(0.5) * h)
    return np.array(
        [
            np.float32(cx - half_w),
            np.float32(cy - half_h),
            np.float32(cx + half_w),
            np.float32(cy + half_h),
        ]
    )


def size_squared(x: FloatArray) -> FloatArray:
    """``[w, h, w, h]`` squared: what the noise of ``cx, cy, w, h`` is relative to."""
    w, h = x[2], x[3]
    return np.array([w * w, h * h, w * w, h * h])


def average_velocity(observations: list[Observation], steps: int) -> FloatArray:
    """Velocity of ``[cx, cy, w, h]`` from ``o[min(steps, c - 1)]`` to ``o[0]``."""
    k = min(steps, len(observations) - 1)
    if k == 0:
        return np.zeros(4)
    new, old = observations[0], observations[k]
    return np.asarray((centre_size(new.box) - centre_size(old.box)) / (new.time - old.time))


def direction_angle(
    observations: list[Observation], detection: FloatArray, steps: int, min_shift: float = 0.0
) -> float:
    """Angle between the track's direction and the direction to ``detection``.

    0 if either is shorter than ``min_shift``, in sizes of the track's latest box.
    """
    c = len(observations)
    if c == 1:
        return 0.0
    track_start = observations[min(steps, c - 1)]
    pair_start = observations[min(steps - 1, c - 1)]
    track_direction = centre(observations[0].box) - centre(track_start.box)
    pair_direction = centre(detection) - centre(pair_start.box)
    size = centre_size(observations[0].box)[2:]
    for direction in (track_direction, pair_direction):
        if math.hypot(*(direction / size)) < float(np.float32(min_shift)):
            return 0.0
    return angle(track_direction, pair_direction)


def lowered(value: float, penalty: float) -> float:
    """``value`` less ``penalty``, but always above 0, so an allowed pair stays allowed."""
    return max(value - penalty, value / DIRECTION_FLOOR, SMALLEST_POSITIVE)


def clamp(value: float, low: float, high: float) -> float:
    """``value``, limited to ``low..high``."""
    return min(max(value, low), high)


def per_tenfold(base: float, step: float, tenfolds: float, low: float, high: float) -> float:
    """``base`` plus ``step`` for every tenfold, within ``low..high``, rounded to float32."""
    value = float(np.float32(base)) + float(np.float32(step)) * tenfolds
    return float(np.float32(clamp(value, low, high)))


def is_valid(row: FloatArray) -> bool:
    """Whether a detection ``[x1, y1, x2, y2, score, class]`` can be used."""
    x1, y1, x2, y2, score, class_id = row
    return bool(
        np.isfinite(row).all()
        and x2 > x1
        and y2 > y1
        and np.max(np.abs(row[:4])) <= MAX_COORDINATE
        and 0 <= score <= 1
        and class_id == int(class_id)
        and abs(class_id) <= MAX_CLASS
    )


def invalid_message(index: int, row: NDArray[np.float32]) -> str:
    """The error for the first invalid detection."""
    x1, y1, x2, y2 = row[:4]
    finite_box = np.isfinite(row[:4]).all() and np.max(np.abs(row[:4])) <= MAX_COORDINATE
    if finite_box and x2 > x1 and y2 > y1:
        what, values = "detection", row.tolist()
    else:
        what, values = "box", row[:4].tolist()
    return (
        f"dets[{index}] is not a valid {what}: {values}. "
        "Use Tracker(..., invalid='drop') to ignore such boxes"
    )


def is_valid_oriented(row: FloatArray) -> bool:
    """Whether an oriented detection ``[cx, cy, w, h, angle, score, class]`` can be used."""
    cx, cy, w, h, angle, score, class_id = row
    if not np.isfinite(row).all():
        return False
    if not (w > 0.0 and h > 0.0 and 0.0 <= score <= 1.0):
        return False
    if class_id != int(class_id) or abs(class_id) > MAX_CLASS:
        return False
    aabb = oriented_aabb(np.array([cx, cy, w, h, normalize_angle(float(angle))]))
    return bool(np.max(np.abs(aabb)) <= MAX_COORDINATE and np.isfinite(aabb).all())


def invalid_message_oriented(index: int, row: NDArray[np.float32]) -> str:
    """The error for the first invalid oriented detection."""
    cx, cy, w, h, angle, _, _ = (float(v) for v in row)
    aabb = oriented_aabb(np.array([cx, cy, w, h, normalize_angle(angle)]))
    finite_box = bool(
        np.isfinite(row[:5]).all()
        and w > 0.0
        and h > 0.0
        and np.max(np.abs(aabb)) <= MAX_COORDINATE
        and np.isfinite(aabb).all()
    )
    if finite_box:
        what, values = "detection", row.tolist()
    else:
        what, values = "box", row[:5].tolist()
    return (
        f"dets[{index}] is not a valid {what}: {values}. "
        "Use Tracker(..., invalid='drop') to ignore such boxes"
    )


def observation_box5(observation: Observation) -> FloatArray:
    """An oriented observation as ``[cx, cy, w, h, angle]``."""
    box = observation.box
    cx, cy = centre(box)
    return np.array(
        [cx, cy, box[2] - box[0], box[3] - box[1], normalize_angle(observation.angle)],
        dtype=np.float64,
    )


def direction_angle_oriented(
    observations: list[Observation], detection: FloatArray, steps: int, min_shift: float = 0.0
) -> float:
    """Angle between an oriented track's direction and the direction to ``detection``.

    ``detection`` is ``[cx, cy, w, h, angle]`` or a box whose first coordinates are its
    centre. The displacement is rotated into the latest box's local frame first.
    """
    c = len(observations)
    if c == 0:
        return 0.0
    latest = observations[0]
    [x1, y1, x2, y2] = latest.box
    per_w, per_h = 1.0 / (x2 - x1), 1.0 / (y2 - y1)
    sin, cos = math.sin(latest.angle), math.cos(latest.angle)

    def local(dx: float, dy: float) -> tuple[float, float]:
        return dx * cos - dy * sin, dx * sin + dy * cos

    def long(lx: float, ly: float) -> bool:
        return bool((lx * per_w) ** 2 + (ly * per_h) ** 2 >= min_shift**2)

    x, y = centre(latest.box)
    x0, y0 = centre(observations[min(steps, c - 1)].box)
    ux, uy = local(x - x0, y - y0)
    track_long = long(ux, uy)
    sx, sy = centre(observations[min(steps - 1, c - 1)].box)
    dx = float(detection[0]) - sx
    dy = float(detection[1]) - sy
    vx, vy = local(dx, dy)
    counts = 1.0 if track_long and long(vx, vy) else 0.0
    if counts == 0.0:
        return 0.0
    return math.atan2(abs(ux * vy - uy * vx), ux * vx + uy * vy)


CAMERA_MIN_STRETCH = 0.01  # along x or y
CAMERA_MAX_STRETCH = 100.0
CAMERA_MAX_SHIFT = 1e6  # pixels
COMBINED_CAMERA = (
    "camera: the skipped frames since the last tracked frame combine to a matrix outside "
    "the limits, so this frame is refused and changes nothing. Send camera=None to track "
    "with the motion kept so far, or call reset()"
)


def checked_camera(camera: npt.ArrayLike) -> FloatArray:
    """``camera`` as a 3 by 3 homogeneous matrix. Raises ValueError if it is not allowed."""
    matrix = np.asarray(camera, dtype=np.float64)
    if matrix.shape != (2, 3):
        got = matrix.shape if matrix.ndim == 2 else f"{matrix.ndim} dimensions"
        raise ValueError(f"camera must have shape [2, 3], got {got}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"camera must hold finite numbers, got {matrix.tolist()}")
    a, b, tx = matrix[0]
    c, d, ty = matrix[1]
    if not a * d - b * c > 0:
        det = a * d - b * c
        raise ValueError(
            f"camera must not mirror or collapse the image: a*d - b*c must be above 0, got {det!r}"
        )
    for axis, name in ((0, "x"), (1, "y")):
        stretch = float(np.linalg.norm(matrix[:, axis]))  # the column (a, c) or (b, d)
        if not CAMERA_MIN_STRETCH <= stretch <= CAMERA_MAX_STRETCH:
            raise ValueError(f"camera stretch {name} must be between 0.01 and 100, got {stretch!r}")
    for name, shift in (("tx", tx), ("ty", ty)):
        if abs(shift) > CAMERA_MAX_SHIFT:
            raise ValueError(f"camera {name} must be between -1000000 and 1000000, got {shift!r}")
    return np.vstack([matrix, [0.0, 0.0, 1.0]])


def within_camera_limits(matrix: FloatArray) -> bool:
    """Whether a 3 by 3 matrix is finite, with stretches and shifts in range."""
    if not np.isfinite(matrix).all():
        return False
    stretches = np.linalg.norm(matrix[:2, :2], axis=0)
    return bool(
        ((stretches >= CAMERA_MIN_STRETCH) & (stretches <= CAMERA_MAX_STRETCH)).all()
        and abs(matrix[0, 2]) <= CAMERA_MAX_SHIFT
        and abs(matrix[1, 2]) <= CAMERA_MAX_SHIFT
    )


def clamp_sizes(x: FloatArray) -> None:
    """Hold each size at the smallest one. A size that is held stops shrinking."""
    for size in (2, 3):
        if x[size] < MIN_SIZE:
            x[size] = MIN_SIZE
            x[size + 4] = max(x[size + 4], 0.0)


def clamp_sizes_oriented(x: FloatArray) -> None:
    """Clamp the ``w, h`` of a five-coordinate state and stop them shrinking."""
    for size in (2, 3):
        if x[size] < MIN_SIZE:
            x[size] = MIN_SIZE
            x[size + 5] = max(x[size + 5], 0.0)


def moved_state_oriented(
    gain: FloatArray, shift: FloatArray, x: FloatArray, p: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """A five-coordinate filter state and covariance after the camera."""
    x = gain @ x + shift
    p = gain @ p @ gain.T
    x_rows, y_rows = [0, 5], [1, 6]
    p[np.ix_(x_rows, y_rows)] = 0.0
    p[np.ix_(y_rows, x_rows)] = 0.0
    clamp_sizes_oriented(x)
    return x, p


def moved_state(
    gain: FloatArray, shift: FloatArray, x: FloatArray, p: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """A filter state ``x [8]`` and ``p [8, 8]`` after the camera, by ``x' = G x + t``."""
    x = gain @ x + shift
    p = gain @ p @ gain.T
    # x and y are independent in the filter. A turn mixes them, and the covariance it
    # creates between them is dropped, as decision 0004 says.
    x_rows, y_rows = [0, 4], [1, 5]
    p[np.ix_(x_rows, y_rows)] = 0.0
    p[np.ix_(y_rows, x_rows)] = 0.0
    clamp_sizes(x)
    return x, p


def moved_box(box: FloatArray, linear: FloatArray, offset: FloatArray) -> FloatArray:
    """An observed box ``[x1, y1, x2, y2]`` after the camera.

    Its centre moves by the matrix, and its sizes by the stretches of its columns, not below
    the smallest size.
    """
    cx, cy, w, h = centre_size(box)
    centre = linear @ np.array([cx, cy]) + offset
    sx, sy = np.linalg.norm(linear, axis=0)
    w, h = max(sx * w, MIN_SIZE), max(sy * h, MIN_SIZE)
    return np.array([centre[0] - w / 2, centre[1] - h / 2, centre[0] + w / 2, centre[1] + h / 2])


class ReferenceEngine:
    """The engine of one video stream. See ``tracky._core._Engine``."""

    def __init__(  # noqa: PLR0912, PLR0915
        self,
        *,
        strong: float,
        weak: float,
        new_track: float,
        strong_per_tenfold: float,
        new_track_per_tenfold: float,
        motion: tuple[int, list[float]],
        replay_gaps: bool,
        stages: list[Stage],
        confirm_hits: int,
        max_unseen_s: float,
        max_tracks: int,
        same_class: bool,
        include: int,
        drop_invalid: bool,
        skip_bad_time: bool,
        edge_margin: float,
        edge_unseen_s: float,
        image_size: tuple[float, float] | None = None,
        appearance: tuple[float, bool] | tuple[float, bool, float] | None = None,
        fade_s: float = 0.0,
        fade_to: float = 0.5,
        new_track_max_iou: float = 1.0,
        per_class: Sequence[ClassOverrideTuple] = (),
        class_groups: Sequence[Sequence[int]] = (),
        geometry: str = "axis_aligned",
        refresh_s: float = 1.0,
        noise_by_score: bool = False,
        noise_score_scale: float = 2.5,
        noise_score_floor: float = 0.25,
        freeze_lost_size: bool = False,
        reentry_unseen_s: float = 0.0,
        reentry_margin: float = 0.0,
        reentry_min_pan: float = 0.35,
        reentry_pan_tau_s: float = 3.0,
    ) -> None:
        """Start with no tracks and no time.

        ``appearance`` is ``(keep, by_score)`` or ``(keep, by_score, refresh_s)``.
        ``fade_s`` and ``fade_to`` are those of ``Lifecycle``; 0 seconds turns fading off.
        ``new_track_max_iou`` is that of ``Lifecycle``; 1 turns suppression off.
        """
        self.strong = float(np.float32(strong))
        self.weak = float(np.float32(weak))
        self.new_track = float(np.float32(new_track))
        self.strong_per_tenfold = strong_per_tenfold
        self.new_track_per_tenfold = new_track_per_tenfold
        self.motion, parameters = motion
        self.noise_by_score = bool(noise_by_score)
        self.noise_score_scale = float(np.float32(noise_score_scale))
        self.noise_score_floor = float(np.float32(noise_score_floor))
        self.freeze_lost_size = bool(freeze_lost_size)
        if self.motion == CONSTANT_VELOCITY:
            if len(parameters) == 9:
                # Extended native tuple: five noise values, then the score-noise
                # settings and the lost-size freeze.
                (
                    by_score,
                    score_scale,
                    score_floor,
                    freeze,
                ) = parameters[5:9]
                self.noise_by_score = bool(by_score)
                self.noise_score_scale = float(np.float32(score_scale))
                self.noise_score_floor = float(np.float32(score_floor))
                self.freeze_lost_size = bool(freeze)
                parameters = parameters[:5]
            # Standard deviations in box sizes, used as variances.
            q_pos, q_vel, r, var_pos, var_vel = (value**2 for value in parameters)
            self.q_pos, self.q_vel, self.r = q_pos, q_vel, r
            self.var_pos, self.var_vel = var_pos, var_vel
        elif self.motion == AVERAGE_VELOCITY:
            self.velocity_steps = int(parameters[0])
        self.reentry_unseen_s = float(reentry_unseen_s)
        self.reentry_margin = float(reentry_margin)
        self.reentry_min_pan = float(np.float32(reentry_min_pan))
        self.reentry_pan_tau_s = float(np.float32(reentry_pan_tau_s))
        self.pan = 0.0
        self.last_dt = 0.0
        self.replay_gaps = replay_gaps
        self.geometry = geometry
        self.oriented = geometry == "oriented"
        self.stages = stages
        # The terms of the stage being matched, read by Shape.
        self.current_terms: list[tuple[int, float]] = [(IOU, 0.0)]
        self.edge_margin = edge_margin
        self.edge_unseen_s = edge_unseen_s
        self.image_size = image_size
        self.fade_s_raw = fade_s
        self.fade_to_raw = fade_to
        self.fade = (fade_s, fade_to) if fade_s > 0 else None
        self.per_class: dict[int, dict[str, Any]] = {}
        for entry in per_class:
            (
                class_id,
                strong_o,
                weak_o,
                new_track_o,
                confirm_o,
                max_unseen_o,
                edge_unseen_o,
                fade_s_o,
                fade_to_o,
                max_iou_o,
            ) = entry
            fields: dict[str, Any] = {}
            if strong_o is not None:
                fields["strong_score"] = float(np.float32(strong_o))
            if weak_o is not None:
                fields["weak_score"] = float(np.float32(weak_o))
            if new_track_o is not None:
                fields["new_track_score"] = float(np.float32(new_track_o))
            if confirm_o is not None:
                fields["confirm_hits"] = int(confirm_o)
            if max_unseen_o is not None:
                fields["max_unseen_s"] = float(max_unseen_o)
            if edge_unseen_o is not None:
                fields["edge_unseen_s"] = float(edge_unseen_o)
            if fade_s_o is not None:
                fields["fade_s"] = float(fade_s_o)
            if fade_to_o is not None:
                fields["fade_to"] = float(np.float32(fade_to_o))
            if max_iou_o is not None:
                fields["new_track_max_iou"] = float(np.float32(max_iou_o))
            self.per_class[class_id] = fields
        self.class_groups = [list(group) for group in class_groups]
        self.class_group_of: dict[int, int] = {}
        for index, group in enumerate(self.class_groups):
            for class_id in group:
                self.class_group_of[int(class_id)] = index
        # The memory exists if some stage matches by appearance or prefers an appearance floor
        # or bonus.
        uses = any(kind == APPEARANCE for stage in stages for kind, _buffer in stage[2]) or any(
            kind not in (DIRECTION, CONFIDENCE, SHAPE, MAHALANOBIS)
            for stage in stages
            for kind, *_ in stage[5]
        )
        if uses and appearance is not None:
            if len(appearance) == 2:
                keep, by_score = appearance
                stored_refresh = refresh_s
            else:
                keep, by_score, stored_refresh = appearance
            self.appearance: tuple[float, bool] | None = (keep, by_score)
            self.refresh_s = float(stored_refresh)
        else:
            self.appearance = None
            self.refresh_s = float(refresh_s)
        self.dim: int | None = None  # embedding width, from the first accepted frame
        # How often each rule applied, for the property test's report.
        self.fired: Counter[str] = Counter()
        self.vectors: list[FloatArray | None] = []  # unit vector of each input row, this frame
        self.confirm_hits = confirm_hits
        self.max_unseen_s = max_unseen_s
        self.current_allowed: NDArray[np.bool_] | None = None  # of the stage; None is all
        self.new_track_max_iou = float(np.float32(new_track_max_iou))
        self.track_aware = self.new_track_max_iou < 1.0 or any(
            fields.get("new_track_max_iou", 1.0) < 1.0 for fields in self.per_class.values()
        )
        self.max_tracks = max_tracks
        self.same_class = same_class
        self.include = include
        self.drop_invalid = drop_invalid
        self.skip_bad_time = skip_bad_time

        self.tracks: list[Track] = []  # always in id order
        self.time: float | None = None
        # Camera motion since the latest tracked frame, from skipped frames; None if none.
        self.kept: FloatArray | None = None
        self.next_id = 1
        self.frames = 0
        self.skipped_frames = 0
        self.invalid_boxes = 0
        self.ignored_boxes = 0
        self.tracks_started = 0
        self.tracks_evicted = 0
        self.tracks_refused = 0
        self.embedder_calls = 0
        self.embedded_boxes = 0
        self.limits = self.adapted_limits(0)  # those of the latest tracked frame

    def override(self, class_id: int) -> dict[str, Any]:
        """The override fields of ``class_id``, or an empty dict."""
        return self.per_class.get(class_id, {})

    def score_of(self, row: FloatArray) -> float:
        """The score column of a detection row."""
        return float(row[5] if self.oriented else row[4])

    def class_of(self, row: FloatArray) -> int:
        """The class column of a detection row."""
        return int(row[6] if self.oriented else row[5])

    def box_of(self, row: FloatArray) -> FloatArray:
        """The box columns of a detection row."""
        return row[:5] if self.oriented else row[:4]

    def weak_for(self, class_id: int) -> float:
        """The weak level of ``class_id``."""
        return float(self.override(class_id).get("weak_score", self.weak))

    def strong_for(self, class_id: int) -> float:
        """The strong level of ``class_id`` for the current frame."""
        fields = self.override(class_id)
        weak = self.weak_for(class_id)
        base = fields.get("strong_score", self.strong)
        return per_tenfold(base, self.strong_per_tenfold, self.limits.tenfolds, weak, 1.0)

    def new_track_for(self, class_id: int) -> float:
        """The new-track level of ``class_id`` for the current frame."""
        fields = self.override(class_id)
        strong = self.strong_for(class_id)
        base = fields.get("new_track_score", self.new_track)
        return per_tenfold(base, self.new_track_per_tenfold, self.limits.tenfolds, strong, 1.0)

    def confirm_hits_for(self, class_id: int) -> int:
        """Matches before a track of ``class_id`` is confirmed."""
        return int(self.override(class_id).get("confirm_hits", self.confirm_hits))

    def max_unseen_for(self, class_id: int) -> float:
        """How long a lost track of ``class_id`` may stay unseen."""
        return float(self.override(class_id).get("max_unseen_s", self.max_unseen_s))

    def edge_unseen_for(self, class_id: int) -> float:
        """How long a lost track of ``class_id`` near the edge may stay unseen."""
        return float(self.override(class_id).get("edge_unseen_s", self.edge_unseen_s))

    def new_track_max_iou_for(self, class_id: int) -> float:
        """The new-track suppression overlap of ``class_id``."""
        return float(self.override(class_id).get("new_track_max_iou", self.new_track_max_iou))

    def classes_match(self, first: int, second: int) -> bool:
        """Whether two class IDs match under ``same_class`` and the class groups."""
        if first == second:
            return True
        if first in self.class_group_of and second in self.class_group_of:
            return self.class_group_of[first] == self.class_group_of[second]
        return False

    def global_fade(self) -> tuple[float, float]:
        """The global fade settings, including any change a test made to ``fade``."""
        if self.fade is not None:
            return self.fade
        return self.fade_s_raw, self.fade_to_raw

    def fade_for(self, class_id: int) -> tuple[float, float] | None:
        """The fade settings of ``class_id``, or None when it does not fade."""
        base_s, base_to = self.global_fade()
        fields = self.override(class_id)
        fade_s = float(fields.get("fade_s", base_s))
        fade_to = float(fields.get("fade_to", base_to))
        if fade_s <= 0.0:
            return None
        return fade_s, fade_to

    def any_fade(self) -> bool:
        """Whether any class fades at all."""
        if self.global_fade()[0] > 0.0:
            return True
        return any(self.fade_for(class_id) is not None for class_id in self.per_class)

    def update(  # noqa: PLR0912, PLR0915, PLR0917
        self,
        dets: NDArray[np.float32],
        time: float,
        camera: npt.ArrayLike | None = None,
        embeddings: npt.ArrayLike | None = None,
        image: object = None,
        embedder: Callable[[object, NDArray[np.float32]], Any] | None = None,
    ) -> tuple[Any, ...]:
        """Track one frame of ``dets [N, 6]`` at ``time`` seconds.

        ``camera`` is the matrix ``[[a, b, tx], [c, d, ty]]`` from the frame of the
        previous call to this one, or None. ``embeddings`` is ``[N, D]``, one row per
        detection, or None. With ``embedder``, only the boxes a selective ReID needs are
        passed to ``embedder(image, boxes)``.
        """
        if embeddings is not None and embedder is not None:
            raise ValueError("pass either embeddings= or embedder=, not both")
        if image is not None and embedder is None:
            raise ValueError("image= needs embedder=; pass both together")
        if embedder is not None and image is None:
            raise ValueError("embedder= needs image=; pass both together")
        if embedder is not None and self.appearance is None:
            raise ValueError(EMBEDDING_UNUSED)
        # Every check comes before any change: the time, then the camera, then the boxes.
        self.check_types(dets, time)
        skip = self.time is not None and time <= self.time
        if skip and not self.skip_bad_time:
            raise ValueError(
                f"timestamp {time} is not after the previous frame at {self.time}. "
                "Use Tracker(..., on_bad_time='skip') to skip such frames"
            )
        motion = self.camera_motion(camera)
        if skip:
            self.skipped_frames += 1
            self.kept = motion  # the next call starts from this frame
            return self.output([], time)
        rows = dets.astype(np.float64)
        if self.oriented:
            valid = [is_valid_oriented(row) for row in rows]
            if not all(valid) and not self.drop_invalid:
                first = valid.index(False)
                raise ValueError(invalid_message_oriented(first, dets[first]))
            for i, ok in enumerate(valid):
                if ok:
                    rows[i, 4] = normalize_angle(rows[i, 4])
        else:
            valid = [is_valid(row) for row in rows]
            if not all(valid) and not self.drop_invalid:
                first = valid.index(False)
                raise ValueError(invalid_message(first, dets[first]))
        vectors = None if embedder is not None else self.embedding_vectors(embeddings, valid)
        # An embedder error rolls the whole frame back, as the engine does.
        saved = copy.deepcopy(self.__dict__) if embedder is not None else None

        # The frame is accepted.
        self.frames += 1
        self.invalid_boxes += valid.count(False)
        self.kept = None
        self.vectors = [] if vectors is None else vectors
        self.tracks = [track for track in self.tracks if not self.expired(track, time)]
        # Tracks have no time before the first frame, so they have nothing to move then.
        if motion is not None:
            self.move_camera(motion)
        dt = 0.0
        if self.time is not None:
            with np.errstate(over="ignore"):  # a huge gap is infinite in float32
                dt = float(np.float32(time - self.time))
            self.move(dt)
        self.last_dt = dt
        self.time = time

        above_weak = self.above_weak(rows, valid)
        self.limits = self.adapted_limits(len(above_weak))
        level = self.split(rows, above_weak)
        if embedder is not None:
            try:
                vectors = self.selective_vectors(rows, valid, level, image, embedder)
            except BaseException:
                if saved is not None:
                    self.__dict__.update(saved)
                raise
            self.vectors = vectors
        matches = self.match(rows, level)
        for t, i in matches.items():
            self.correct(self.tracks[t], rows[i], i, time)
        for t, i in matches.items():
            # Only strong detections change the memory, with the level in use this frame.
            vector = self.vectors[i]
            if vector is None:
                continue
            if self.score_of(rows[i]) > self.strong_for(self.class_of(rows[i])):
                self.remember(self.tracks[t], vector, self.score_of(rows[i]), time)
            else:
                self.fired["weak match, memory kept"] += 1
        self.drop_unmatched(set(matches), time, motion)
        used = set(matches.values())
        candidates = [
            i
            for i in sorted(level)
            if i not in used
            and level[i] == STRONG
            and self.score_of(rows[i]) > self.new_track_for(self.class_of(rows[i]))
        ]
        if self.track_aware:
            candidates.sort(key=lambda i: (-self.score_of(rows[i]), i))
        for i in candidates:
            self.start(rows[i], i, time)

        wanted = CONFIRMED | self.include
        return self.output([t for t in self.tracks if t.state & wanted], time)

    def embedding_vectors(
        self, embeddings: npt.ArrayLike | None, valid: list[bool]
    ) -> list[FloatArray | None]:
        """Check ``embeddings`` and return the unit vector of each valid row, or None.

        Raises ValueError, and changes nothing, if they are not allowed. A frame without
        detections takes ``[0, D]`` or an empty list.
        """
        count = len(valid)
        if self.appearance is None:
            if embeddings is not None:
                raise ValueError(EMBEDDING_UNUSED)
            return [None] * count
        if embeddings is None:
            if count:
                raise ValueError(EMBEDDING_MISSING)
            return []
        matrix = self.embedding_matrix(embeddings, count)
        if matrix is None or count == 0:
            return []  # an empty list, or [0, D] for a frame without detections
        vectors: list[FloatArray | None] = [None] * count
        for i in range(count):
            if not valid[i]:
                continue  # a dropped detection takes its embedding with it
            row = matrix[i]
            if not np.isfinite(row).all():
                bad = row[~np.isfinite(row)][0]
                raise ValueError(f"embeddings must hold finite numbers, got {bad} in row {i}")
            peak = float(np.abs(row).max())
            if peak == 0:
                self.fired["zero rows: no embedding"] += 1
                continue  # a row of zeros means no embedding
            unit = row / peak
            vectors[i] = unit / np.linalg.norm(unit)
        self.dim = matrix.shape[1]  # only now: every check has passed
        return vectors

    def embedding_matrix(self, embeddings: npt.ArrayLike, count: int) -> FloatArray | None:
        """The embeddings as float64 ``[count, D]``, checked for shape and width.

        None for an empty list. Raises ValueError, and changes nothing, if they are not allowed.
        """
        try:
            # Too large for float32 is infinite, and refused by the caller.
            with np.errstate(over="ignore"):
                given = np.asarray(embeddings, dtype=np.float32)
        except ValueError as error:  # ragged, or not numbers
            raise ValueError(EMBEDDING_RAGGED) from error
        if given.shape == (0,) and count == 0:
            return None
        matrix = given.astype(np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != count:
            raise ValueError(
                f"embeddings must be [N, D] with one row per detection, got {matrix.shape}"
            )
        width = matrix.shape[1]
        if not 1 <= width <= MAX_EMBEDDING_WIDTH:
            raise ValueError(
                f"embeddings must have between 1 and {MAX_EMBEDDING_WIDTH} numbers per row, "
                f"got {width}"
            )
        if self.dim is not None and width != self.dim:
            raise ValueError(
                f"embeddings must keep the width of the first frame until reset(), "
                f"{self.dim}, got {width}"
            )
        return matrix

    def update_with_embedder(
        self,
        dets: NDArray[np.float32],
        time: float,
        camera: npt.ArrayLike | None = None,
        image: object = None,
        embedder: Callable[[object, NDArray[np.float32]], Any] | None = None,
    ) -> tuple[Any, ...]:
        """Track one frame with selective ReID, calling ``embedder(image, boxes)``."""
        if image is None or embedder is None:
            raise ValueError("update_with_embedder needs both image and embedder")
        return self.update(dets, time, camera, image=image, embedder=embedder)

    def selective_vectors(  # noqa: PLR0912, PLR0915
        self,
        rows: FloatArray,
        valid: list[bool],
        level: dict[int, int],
        image: object,
        embedder: Callable[[object, NDArray[np.float32]], Any],
    ) -> list[FloatArray | None]:
        """Embeddings of only the detections the selective ReID needs, or None.

        The selection rule is the engine's: see the task specification and
        ``crates/engine/src/engine.rs``.
        """
        count = len(rows)
        vectors: list[FloatArray | None] = [None] * count
        det_overlaps = [0] * count
        det_first = [0] * count
        track_overlaps = [0] * len(self.tracks)
        track_boxes = [
            oriented_aabb(track.box5()) if self.oriented else track.box() for track in self.tracks
        ]
        det_boxes: list[FloatArray | None] = [
            (None if not valid[i] else oriented_aabb(rows[i, :5]) if self.oriented else rows[i, :4])
            for i in range(count)
        ]
        for t, track_box in enumerate(track_boxes):
            tx1, ty1, tx2, ty2 = (float(v) for v in track_box)
            for i in range(count):
                detection_box = det_boxes[i]
                if detection_box is None:
                    continue
                dx1, dy1, dx2, dy2 = (float(v) for v in detection_box)
                if min(tx2, dx2) - max(tx1, dx1) > 0.0 and min(ty2, dy2) - max(ty1, dy1) > 0.0:
                    if det_overlaps[i] == 0:
                        det_first[i] = t
                    det_overlaps[i] += 1
                    track_overlaps[t] += 1
        appearance_can_match = any(
            any(kind == APPEARANCE for kind, _ in stage[2])
            and stage[0] & STRONG != 0
            and any(track.state & stage[1] for track in self.tracks)
            for stage in self.stages
        )
        selected: list[int] = []
        for i in range(count):
            if not valid[i] or level.get(i) != STRONG:
                continue
            overlaps = det_overlaps[i]
            if overlaps == 0:
                need = (
                    self.score_of(rows[i]) > self.new_track_for(self.class_of(rows[i]))
                    or appearance_can_match
                )
            elif overlaps == 1:
                t = det_first[i]
                track = self.tracks[t]
                need = (
                    track.state == LOST
                    or track_overlaps[t] >= 2
                    or track.vector is None
                    or (self.time is not None and self.time - track.last_embedded > self.refresh_s)
                )
            else:
                need = True
            if need:
                selected.append(i)
        if not selected:
            return vectors
        boxes = np.ascontiguousarray(
            [oriented_aabb(rows[i, :5]) if self.oriented else rows[i, :4] for i in selected],
            dtype=np.float32,
        )
        with np.errstate(over="ignore"):
            given = np.asarray(embedder(image, boxes), dtype=np.float32)
        shape = given.shape
        if given.ndim != 2:
            raise ValueError(f"embedder must return [K, D], got shape {shape}")
        width = shape[1]
        if not 1 <= width <= MAX_EMBEDDING_WIDTH:
            raise ValueError(
                f"embeddings must have between 1 and {MAX_EMBEDDING_WIDTH} numbers per row, "
                f"got {width}"
            )
        if given.size != len(selected) * width:
            raise ValueError(
                f"embeddings must be [N, D] with one row per detection, got {given.size} "
                f"numbers for {len(selected)} detections"
            )
        if self.dim is not None and width != self.dim:
            raise ValueError(
                f"embeddings must keep the width of the first frame until reset(), "
                f"{self.dim}, got {width}"
            )
        matrix = given.astype(np.float64)
        for k, i in enumerate(selected):
            row = matrix[k]
            if not np.isfinite(row).all():
                bad = row[~np.isfinite(row)][0]
                raise ValueError(f"embeddings must hold finite numbers, got {bad} in row {i}")
            peak = float(np.abs(row).max())
            if peak == 0:
                continue
            unit = row / peak
            vectors[i] = unit / np.linalg.norm(unit)
        self.dim = width
        self.embedder_calls += 1
        self.embedded_boxes += len(selected)
        return vectors

    def remember(
        self, track: Track, vector: FloatArray, score: float, time: float | None = None
    ) -> bool:
        """Update the memory ``e`` of a track with the embedding of a strong detection.

        Returns whether the memory was created or mixed. Updates ``last_embedded`` when
        ``time`` is given.
        """
        assert self.appearance is not None
        if track.vector is None:
            self.fired["memory: first embedding"] += 1
            track.vector = vector.copy()
            if time is not None:
                track.last_embedded = time
            return True
        keep, by_score = self.appearance
        share = keep  # the weight of e
        if by_score:
            self.fired["memory: weight from the score"] += 1
            strong = self.strong_for(track.class_id)
            share = keep + (1 - keep) * (1 - (score - strong) / (1 - strong))
        mixed = share * track.vector + (1 - share) * vector
        length = float(np.linalg.norm(mixed))
        if length < ZERO_LENGTH:
            self.fired["memory: result of length 0, kept"] += 1
            return False  # e stays
        self.fired["memory: mixed"] += 1
        track.vector = mixed / length
        if time is not None:
            track.last_embedded = time
        return True

    def cosine(self, track: Track, index: int) -> float | None:
        """The cosine of a track's memory and a detection's embedding, or None."""
        vector = self.vectors[index]
        if track.vector is None or vector is None:
            return None
        return float(track.vector @ vector)

    def check_types(self, dets: NDArray[np.float32], time: float) -> None:
        """Check the type and shape of the boxes, and that the time is finite."""
        if dets.dtype != np.float32:
            raise TypeError(f"dets must be float32, got {dets.dtype}")
        width = 7 if self.oriented else 6
        if dets.ndim != 2 or dets.shape[1] != width:
            raise ValueError(f"dets must have shape [N, {width}], got {dets.shape}")
        if not math.isfinite(time):
            raise ValueError(f"timestamp must be finite, got {time}")

    def camera_motion(self, camera: npt.ArrayLike | None) -> FloatArray | None:
        """The camera motion since the latest tracked frame, once this call's is added.

        Raises ValueError, and changes nothing, if the matrix or its combination is
        not allowed. Without a matrix, the motion kept so far still applies.
        """
        if camera is None:
            return self.kept
        matrix = checked_camera(camera)
        if self.kept is None:
            return matrix
        # This matrix starts from the frame of the skipped call, so it comes second.
        combined: FloatArray = matrix @ self.kept
        if not within_camera_limits(combined):
            raise ValueError(COMBINED_CAMERA)
        return combined

    def move_camera(self, matrix: FloatArray) -> None:
        """Move every track by a 3 by 3 camera matrix, from the previous call to this one.

        The filter state moves by ``G``: centre by the 2 by 2 part, velocity by the same
        part, sizes by the stretch of their column (``x' = G x + t``). The covariance
        moves by ``G P G^T``. Observed boxes and the state kept for replays move the
        same way, see ``moved_state`` and ``moved_box``.
        """
        linear, offset = matrix[:2, :2], matrix[:2, 2]
        sx, sy = np.linalg.norm(linear, axis=0)
        rot = math.atan2(matrix[0, 1] - matrix[1, 0], matrix[0, 0] + matrix[1, 1])
        if self.oriented:
            gain = np.eye(10)
            gain[:2, :2] = linear  # centre
            gain[5:7, 5:7] = linear  # velocity of the centre
            gain[2, 2] = gain[7, 7] = sx  # width and its velocity
            gain[3, 3] = gain[8, 8] = sy  # height and its velocity
            shift = np.zeros(10)
            shift[:2] = offset
            shift[4] = rot  # angle position only
            for track in self.tracks:
                track.x, track.p = moved_state_oriented(gain, shift, track.x, track.p)
                track.filter_at_last = moved_state_oriented(gain, shift, *track.filter_at_last)
                track.observations = [
                    Observation(
                        moved_box(o.box, linear, offset),
                        o.time,
                        normalize_angle(o.angle + rot),
                    )
                    for o in track.observations
                ]
            return
        gain = np.eye(8)
        gain[:2, :2] = linear  # centre
        gain[4:6, 4:6] = linear  # velocity of the centre
        gain[2, 2] = gain[6, 6] = sx  # width and its velocity
        gain[3, 3] = gain[7, 7] = sy  # height and its velocity
        shift = np.zeros(8)
        shift[:2] = offset
        for track in self.tracks:
            track.x, track.p = moved_state(gain, shift, track.x, track.p)
            track.filter_at_last = moved_state(gain, shift, *track.filter_at_last)
            track.observations = [
                Observation(moved_box(o.box, linear, offset), o.time) for o in track.observations
            ]

    def above_weak(self, rows: FloatArray, valid: list[bool]) -> list[int]:
        """The valid detections that are not ignored."""
        kept = []
        for i, row in enumerate(rows):
            if not valid[i]:
                continue
            if self.score_of(row) > self.weak_for(self.class_of(row)):
                kept.append(i)
            else:
                self.ignored_boxes += 1
        return kept

    def adapted_limits(self, objects: int) -> Limits:
        """The limits of a frame with ``objects`` detections above ``weak``."""
        tenfolds = math.log10(max(objects, 1))
        strong = per_tenfold(self.strong, self.strong_per_tenfold, tenfolds, self.weak, 1.0)
        new_track = per_tenfold(self.new_track, self.new_track_per_tenfold, tenfolds, strong, 1.0)
        min_similarity = []
        for _dets, _tracks, terms, minimum, step, _prefer in self.stages:
            low = 1 / 3 if any(kind == BBSI for kind, _buffer in terms) else 0.0
            min_similarity.append(per_tenfold(minimum, step, tenfolds, low, HIGHEST_MIN_SIMILARITY))
        return Limits(strong, new_track, min_similarity, tenfolds)

    def split(self, rows: FloatArray, above_weak: list[int]) -> dict[int, int]:
        """``{input row: STRONG or WEAK}``."""
        return {
            i: STRONG if self.score_of(rows[i]) > self.strong_for(self.class_of(rows[i])) else WEAK
            for i in above_weak
        }

    def move(self, dt: float) -> None:
        """Predict every track and remove those that stopped being usable."""
        if self.motion == CONSTANT_VELOCITY and self.freeze_lost_size and self.time is not None:
            width_velocity, height_velocity = (7, 8) if self.oriented else (6, 7)
            for track in self.tracks:
                if track.last_seen < self.time:
                    track.x[width_velocity] = 0.0
                    track.x[height_velocity] = 0.0
        usable = []
        for track in self.tracks:
            with np.errstate(all="ignore"):
                self.predict_track(track, dt)
                finite = bool(
                    np.isfinite(track.x.astype(np.float32)).all()
                    and np.isfinite(track.p.astype(np.float32)).all()
                )
            if self.oriented:
                aabb = oriented_aabb(track.box5())
                good = finite and bool(
                    np.isfinite(aabb).all() and np.max(np.abs(aabb)) <= MAX_COORDINATE
                )
            else:
                good = finite and bool(np.max(np.abs(track.box())) <= MAX_COORDINATE)
            if good:
                usable.append(track)
        self.tracks = usable

    def predict_track(self, track: Track, dt: float) -> None:
        """Move one track ``dt`` seconds forward with the motion model."""
        if self.oriented:
            self.predict_track_oriented(track, dt)
            return
        if self.motion == STATIONARY:
            return
        if self.motion == CONSTANT_VELOCITY:
            s2 = size_squared(track.x)  # the sizes before this step
            track.x, track.p = predict(track.x, track.p, dt, self.q_pos * s2, self.q_vel * s2)
        else:
            track.x[:4] += track.x[4:] * dt
        clamp_sizes(track.x)

    def predict_track_oriented(self, track: Track, dt: float) -> None:
        """Move one oriented track ``dt`` seconds forward with the motion model."""
        if self.motion == STATIONARY:
            return
        if self.motion == CONSTANT_VELOCITY:
            w, h = track.x[2], track.x[3]
            s2 = np.array([w * w, h * h, w * w, h * h, 1.0])
            track.x, track.p = predict_5(track.x, track.p, dt, self.q_pos * s2, self.q_vel * s2)
        else:
            track.x[:5] += track.x[5:] * dt
        clamp_sizes_oriented(track.x)

    def track_bits(self, track: Track) -> int:
        """The state bits a track has this frame: its state, plus reentry for away lost ones."""
        if track.state == TENTATIVE:
            return TENTATIVE
        if track.state == CONFIRMED:
            return CONFIRMED
        if track.away:
            assert self.time is not None
            max_unseen = self.max_unseen_for(track.class_id)
            within = self.time - track.last_seen <= max_unseen + TIME_MARGIN
            return REENTRY | (LOST if within else 0)
        return LOST

    def match(self, rows: FloatArray, level: dict[int, int]) -> dict[int, int]:
        """Run the stages. Returns ``{track position: detection row}``.

        No track changes here, so each stage sees the states of the start of the frame.
        """
        matches: dict[int, int] = {}
        for number, (dets_bits, state_bits, terms, _, _, prefer) in enumerate(self.stages):
            tracks = [
                t
                for t, track in enumerate(self.tracks)
                if t not in matches and self.track_bits(track) & state_bits
            ]
            used = set(matches.values())
            dets = [i for i in sorted(level) if i not in used and level[i] & dets_bits]
            before, similarity = self.similarity(tracks, rows, dets, terms)
            # The faded similarity alone decides which pairs are allowed.
            allowed = similarity > self.limits.min_similarity[number]
            if self.same_class:
                for a, t in enumerate(tracks):
                    for b, i in enumerate(dets):
                        allowed[a, b] &= self.classes_match(
                            self.tracks[t].class_id, self.class_of(rows[i])
                        )
            # The largest sum of adjusted values over allowed pairs.
            self.current_terms = terms
            self.current_allowed = allowed
            values = self.adjusted(tracks, rows, dets, similarity, prefer, before=before)
            for a, b in best_matching(np.where(allowed, values, 0.0)):
                matches[tracks[a]] = dets[b]
        return matches

    def similarity(
        self,
        tracks: list[int],
        rows: FloatArray,
        dets: list[int],
        terms: list[tuple[int, float]],
    ) -> tuple[FloatArray, FloatArray]:
        """The product of the terms for every pair, as ``[tracks, dets]``, before and after fading.

        Fading comes after ``Score``. The floor reads the first, and the minimum, the class check
        and the preferences the second. Both are rounded to float32, as the engine rounds them,
        so that a product that underflows is 0 in both.
        """
        before = self.product(tracks, rows, dets, terms).astype(np.float32).astype(np.float64)
        # An appearance stage never fades: a look does not depend on where a track was last seen.
        if not self.any_fade() or any(kind == APPEARANCE for kind, _buffer in terms):
            return before, before
        faded = before * self.fade_factors(tracks)[:, None]
        return before, faded.astype(np.float32).astype(np.float64)

    def fade_factors(self, tracks: list[int]) -> FloatArray:
        """The factor of each track: 1 unless it is lost when this frame begins.

        A lost track gets ``max(exp(-unseen_s / fade_s), fade_to)``, where ``unseen_s`` is the
        time of this frame minus the time of its last match. The factor is rounded to float32.
        """
        factors = np.ones(len(tracks))
        if not self.any_fade():
            return factors
        assert self.time is not None
        for a, t in enumerate(tracks):
            track = self.tracks[t]
            if track.state == LOST:
                fade = self.fade_for(track.class_id)
                if fade is None:
                    continue
                fade_s, fade_to = fade
                unseen_s = self.time - track.last_seen
                factors[a] = float(np.float32(max(math.exp(-unseen_s / fade_s), fade_to)))
                self.fired["fade: lost track in a stage"] += 1
        return factors

    def product(  # noqa: PLR0912, PLR0915
        self,
        tracks: list[int],
        rows: FloatArray,
        dets: list[int],
        terms: list[tuple[int, float]],
    ) -> FloatArray:
        """The product of the terms for every pair, as ``[tracks, dets]``."""
        if self.oriented:
            predicted = np.array([self.tracks[t].box5() for t in tracks], dtype=np.float64).reshape(
                -1, 5
            )
            last_seen = np.array(
                [observation_box5(self.tracks[t].observations[0]) for t in tracks],
                dtype=np.float64,
            ).reshape(-1, 5)
            detections = rows[dets, :5]
            measure = next(
                kind for kind, _buffer in terms if kind in (IOU, IOU_LAST_SEEN, BBSI, APPEARANCE)
            )
            overlap_tracks = last_seen if measure == IOU_LAST_SEEN else predicted
            result = np.ones((len(tracks), len(dets)))
            for kind, buffer in terms:
                if kind == IOU:
                    result *= oriented_iou_matrix(predicted, detections, buffer)
                elif kind == IOU_LAST_SEEN:
                    result *= oriented_iou_matrix(last_seen, detections, buffer)
                elif kind == BBSI:
                    result *= oriented_bbsi_matrix(predicted, detections)
                elif kind == APPEARANCE:
                    cos = np.zeros((len(tracks), len(dets)))
                    for a, t in enumerate(tracks):
                        vector = self.tracks[t].vector
                        if vector is None:
                            continue
                        for b, i in enumerate(dets):
                            other = self.vectors[i]
                            if other is None:
                                continue
                            cos[a, b] = clamp(float(vector @ other), 0.0, 1.0)
                    result *= cos
                elif kind == HEIGHT_OVERLAP:
                    track_aabb = np.array(
                        [oriented_aabb(box) for box in overlap_tracks], dtype=np.float64
                    ).reshape(-1, 4)
                    det_aabb = np.array(
                        [oriented_aabb(box) for box in detections], dtype=np.float64
                    ).reshape(-1, 4)
                    result *= height_overlap_matrix(track_aabb, det_aabb)
                else:
                    assert kind == SCORE
                    result *= rows[dets, 5]
            return result
        predicted = np.array([self.tracks[t].box() for t in tracks]).reshape(-1, 4)
        last_seen = np.array([self.tracks[t].observations[0].box for t in tracks]).reshape(-1, 4)
        detections = rows[dets, :4]
        # HeightOverlap uses the same track box as the stage's spatial measure.
        measure = next(
            kind for kind, _buffer in terms if kind in (IOU, IOU_LAST_SEEN, BBSI, APPEARANCE)
        )
        overlap_tracks = last_seen if measure == IOU_LAST_SEEN else predicted
        result = np.ones((len(tracks), len(dets)))
        for kind, buffer in terms:
            if kind == IOU:
                result *= iou_matrix(predicted, detections, buffer)
            elif kind == IOU_LAST_SEEN:
                result *= iou_matrix(last_seen, detections, buffer)
            elif kind == BBSI:
                result *= bbsi_matrix(predicted, detections)
            elif kind == APPEARANCE:
                cos = np.zeros((len(tracks), len(dets)))
                for a, t in enumerate(tracks):
                    vector = self.tracks[t].vector
                    if vector is None:
                        continue
                    for b, i in enumerate(dets):
                        other = self.vectors[i]
                        if other is None:
                            continue
                        cos[a, b] = clamp(float(vector @ other), 0.0, 1.0)
                result *= cos
            elif kind == HEIGHT_OVERLAP:
                result *= height_overlap_matrix(overlap_tracks, detections)
            else:
                assert kind == SCORE
                result *= rows[dets, 4]
        return result

    def adjusted(  # noqa: PLR0912 (one preference after another, read in order)
        self,
        tracks: list[int],
        rows: FloatArray,
        dets: list[int],
        similarity: FloatArray,
        prefer: list[tuple[int, float, float, float]],
        *,
        before: FloatArray | None = None,
    ) -> FloatArray:
        """What each pair counts in the assignment, in the order of the design.

        The similarity, then the appearance floor and bonus, then the direction, then the
        confidence, shape and Mahalanobis cues. Each step works on the value the step
        before left. The floor's test reads ``before``, the similarity before fading (the
        same as ``similarity`` without fading); the value it raises is the faded one.
        The bonus compares a pair with the others of ``current_allowed``.
        """
        if before is None:
            before = similarity
        kinds = {kind: (a, b, c) for kind, a, b, c in prefer}
        values = similarity.copy()
        if APPEARANCE_FLOOR in kinds:
            max_distance, min_iou, _ = kinds[APPEARANCE_FLOOR]
            for a, t in enumerate(tracks):
                for b, i in enumerate(dets):
                    cos = self.cosine(self.tracks[t], i)
                    if cos is not None and 1 - cos < max_distance and before[a, b] > min_iou:
                        raised = 1 - (1 - cos) / 2
                        if raised > values[a, b]:
                            self.fired["floor: raised a pair"] += 1
                        values[a, b] = max(values[a, b], raised)
        if APPEARANCE_BONUS in kinds:
            weight, boost, _ = kinds[APPEARANCE_BONUS]
            values = self.bonus(tracks, dets, values, weight, boost)
        if DIRECTION in kinds:
            per_radian, steps, min_shift = kinds[DIRECTION]
            for a, t in enumerate(tracks):
                for b, i in enumerate(dets):
                    observations = self.tracks[t].observations
                    if self.oriented:
                        turn = direction_angle_oriented(
                            observations, rows[i, :5], int(steps), min_shift
                        )
                    else:
                        turn = direction_angle(observations, rows[i, :4], int(steps), min_shift)
                    values[a, b] = lowered(values[a, b], per_radian * turn)
        if CONFIDENCE in kinds:
            weight, _, _ = kinds[CONFIDENCE]
            values = self.confidence(tracks, rows, dets, values, weight)
        if SHAPE in kinds:
            weight, _, _ = kinds[SHAPE]
            values = self.shape(tracks, rows, dets, values, weight)
        if MAHALANOBIS in kinds:
            weight, _, _ = kinds[MAHALANOBIS]
            values = self.mahalanobis(tracks, rows, dets, values, weight)
        return values

    def lower_to_best(
        self, values: FloatArray, cue: FloatArray, known: NDArray[np.bool_] | None = None
    ) -> FloatArray:
        """Lower each allowed pair by what its cue lacks to the best alternative.

        The alternatives are the allowed pairs of the same track and of the same detection.
        Pairs that are not ``known`` have no cue: they keep their value and do not count.
        """
        counted = np.ones(values.shape, bool) if known is None else known
        if self.current_allowed is not None:
            counted = counted & self.current_allowed
        out = values.copy()
        for a, b in zip(*np.nonzero(counted), strict=True):
            top = np.max(np.append(cue[a][counted[a]], cue[:, b][counted[:, b]]))
            out[a, b] = lowered(values[a, b], top - cue[a, b])
        return out

    def shape(
        self,
        tracks: list[int],
        rows: FloatArray,
        dets: list[int],
        values: FloatArray,
        weight: float,
    ) -> FloatArray:
        """Lower every pair by BoostTrack++'s shape cue, rounded to float32 as the engine does."""
        if self.oriented:
            predicted = np.array([self.tracks[t].box5() for t in tracks], dtype=np.float64).reshape(
                -1, 5
            )
            last_seen = np.array(
                [observation_box5(self.tracks[t].observations[0]) for t in tracks],
                dtype=np.float64,
            ).reshape(-1, 5)
            measure = next(
                (
                    kind
                    for kind, _buffer in self.current_terms
                    if kind in (IOU, IOU_LAST_SEEN, BBSI, APPEARANCE)
                ),
                IOU,
            )
            boxes = last_seen if measure == IOU_LAST_SEEN else predicted
            detections = rows[dets, :5]
            cue = np.zeros_like(values)
            for a in range(len(tracks)):
                track_angle = boxes[a][4]
                track_width, track_height = boxes[a][2], boxes[a][3]
                for b in range(len(dets)):
                    det_width, det_height, _ = align_oriented(
                        track_angle, detections[b][2], detections[b][3], detections[b][4]
                    )
                    largest_w = max(track_width, det_width)
                    largest_h = max(track_height, det_height)
                    dw = abs(track_width - det_width) / largest_w if largest_w > 0.0 else 0.0
                    dh = abs(track_height - det_height) / largest_h if largest_h > 0.0 else 0.0
                    cue[a, b] = weight * math.exp(-(dw + dh))
            return self.lower_to_best(values, cue).astype(np.float32).astype(np.float64)
        predicted = np.array([self.tracks[t].box() for t in tracks]).reshape(-1, 4)
        last_seen = np.array([self.tracks[t].observations[0].box for t in tracks]).reshape(-1, 4)
        measure = next(
            (
                kind
                for kind, _buffer in self.current_terms
                if kind in (IOU, IOU_LAST_SEEN, BBSI, APPEARANCE)
            ),
            IOU,
        )
        boxes = last_seen if measure == IOU_LAST_SEEN else predicted
        detections = rows[dets, :4]
        cue = np.zeros_like(values)
        for a in range(len(tracks)):
            track_width = boxes[a, 2] - boxes[a, 0]
            track_height = boxes[a, 3] - boxes[a, 1]
            for b in range(len(dets)):
                det_width = detections[b, 2] - detections[b, 0]
                det_height = detections[b, 3] - detections[b, 1]
                largest_w = max(track_width, det_width)
                largest_h = max(track_height, det_height)
                dw = abs(track_width - det_width) / largest_w if largest_w > 0.0 else 0.0
                dh = abs(track_height - det_height) / largest_h if largest_h > 0.0 else 0.0
                cue[a, b] = weight * math.exp(-(dw + dh))
        return self.lower_to_best(values, cue).astype(np.float32).astype(np.float64)

    def mahalanobis(
        self,
        tracks: list[int],
        rows: FloatArray,
        dets: list[int],
        values: FloatArray,
        weight: float,
    ) -> FloatArray:
        """Add BoostTrack++'s Kalman cue, rounded to float32 as the engine does."""
        if self.oriented:
            predicted = np.array([self.tracks[t].box5() for t in tracks], dtype=np.float64).reshape(
                -1, 5
            )
            detections = rows[dets, :5]
            cue = np.zeros_like(values)
            for a, t in enumerate(tracks):
                track = self.tracks[t]
                t_box = predicted[a]
                p_pp = np.array(
                    [track.p[0, 0], track.p[1, 1], track.p[2, 2], track.p[3, 3], track.p[4, 4]]
                )
                w, h = track.x[2], track.x[3]
                variance = np.array(
                    [
                        p_pp[0] + self.r * w * w,
                        p_pp[1] + self.r * h * h,
                        p_pp[2] + self.r * w * w,
                        p_pp[3] + self.r * h * h,
                        p_pp[4] + self.r,
                    ]
                )
                for b in range(len(dets)):
                    det = detections[b]
                    dw, dh, da = align_oriented(t_box[4], det[2], det[3], det[4])
                    d_box = np.array([det[0], det[1], dw, dh, da])
                    d2 = 0.0
                    for k in range(5):
                        if variance[k] > 0.0:
                            diff = t_box[k] - d_box[k]
                            d2 += diff * diff / variance[k]
                    cue[a, b] = weight * math.exp(-d2 / 9.4877)
            return self.lower_to_best(values, cue).astype(np.float32).astype(np.float64)
        predicted = np.array([self.tracks[t].box() for t in tracks]).reshape(-1, 4)
        detections = rows[dets, :4]
        cue = np.zeros_like(values)
        for a, t in enumerate(tracks):
            track = self.tracks[t]
            t_box = centre_size(predicted[a])
            p_pp = np.array([track.p[0, 0], track.p[1, 1], track.p[2, 2], track.p[3, 3]])
            variance = p_pp + self.r * size_squared(track.x)
            for b in range(len(dets)):
                d_box = centre_size(detections[b])
                d2 = 0.0
                for k in range(4):
                    if variance[k] > 0.0:
                        diff = t_box[k] - d_box[k]
                        d2 += diff * diff / variance[k]
                cue[a, b] = weight * math.exp(-d2 / 9.4877)
        return self.lower_to_best(values, cue).astype(np.float32).astype(np.float64)

    def confidence(
        self,
        tracks: list[int],
        rows: FloatArray,
        dets: list[int],
        values: FloatArray,
        weight: float,
    ) -> FloatArray:
        """Lower every pair by Hybrid-SORT's confidence cue, the difference of the scores."""
        out = values.copy()
        for a, t in enumerate(tracks):
            track_score = self.tracks[t].score
            for b, i in enumerate(dets):
                out[a, b] = lowered(
                    values[a, b], weight * abs(track_score - self.score_of(rows[i]))
                )
        return out

    def bonus(
        self, tracks: list[int], dets: list[int], values: FloatArray, weight: float, boost: float
    ) -> FloatArray:
        """Lower every pair by what its appearance bonus lacks to the best alternative.

        The alternatives are the allowed pairs of the same track and of the same detection.
        A pair without a cosine keeps its value.

        The cosines of all pairs of the stage decide how clearly each track and each
        detection stands out: the gap between its best and second best cosine, at most
        ``boost``. With one candidate the gap is ``boost``.
        """
        cos = np.full((len(tracks), len(dets)), np.nan)
        for a, t in enumerate(tracks):
            for b, i in enumerate(dets):
                value = self.cosine(self.tracks[t], i)
                if value is not None:
                    cos[a, b] = value
        known = ~np.isnan(cos)
        stand_out_track, stand_out_det = self.stand_out(cos, values, boost)
        bonus = np.zeros_like(values)
        for ta, db in zip(*np.nonzero(known), strict=True):
            share = weight + (stand_out_track[ta] + stand_out_det[db]) / 2
            bonus[ta, db] = share * max(cos[ta, db], 0.0)
        out = self.lower_to_best(values, bonus, known)
        self.fired["bonus: lowered a pair"] += int((out < values).sum())
        return out

    def stand_out(
        self, cos: FloatArray, _values: FloatArray, boost: float
    ) -> tuple[FloatArray, FloatArray]:
        """How clearly each track and each detection has one best cosine, over every pair."""

        def gap(scores: FloatArray) -> float:
            scores = scores[~np.isnan(scores)]
            if scores.size == 0:
                return 0.0
            if scores.size == 1:
                return boost
            best, second = np.sort(scores)[-1], np.sort(scores)[-2]
            return min(boost, float(best - second))

        return np.array([gap(row) for row in cos]), np.array([gap(column) for column in cos.T])

    def r_scale_for_score(self, score: float) -> float:
        """The measurement variance multiplier of a detection, from its score."""
        if not self.noise_by_score:
            return 1.0
        scale = np.float32(self.noise_score_scale)
        floor = np.float32(self.noise_score_floor)
        value = np.float32(scale * np.float32(np.float32(1.0) - np.float32(score)))
        return float(value if value > floor else floor)

    def correct(  # noqa: PLR0912
        self, track: Track, row: FloatArray, index: int, time: float
    ) -> None:
        """Apply a matched detection to a track."""
        previous = track.observations[0]
        if self.oriented:
            cx, cy, w, h, angle = (float(v) for v in row[:5])
            box = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float64)
            track.observations.insert(0, Observation(box, time, normalize_angle(angle)))
            det = row[:5]
            r_scale = self.r_scale_for_score(float(row[5]))
            if self.motion == STATIONARY:
                self.follow_oriented(track, 0)
            elif self.motion == AVERAGE_VELOCITY:
                self.follow_oriented(track, self.velocity_steps)
            elif self.replay_gaps and track.misses > 0:
                if not self.replay_gap_oriented(
                    track, previous, track.observations[0], r_scale=r_scale
                ):
                    self.kalman_correct_oriented(track, det, r_scale=r_scale)
            else:
                self.kalman_correct_oriented(track, det, r_scale=r_scale)
            track.filter_at_last = (track.x.copy(), track.p.copy())
            track.misses = 0
            track.score = float(row[5])
            track.class_id = int(row[6])
            track.det_index = index
            track.hits += 1
            track.last_seen = time
            track.away = False
            if track.state == LOST or track.hits >= self.confirm_hits_for(int(row[6])):
                track.state = CONFIRMED
            return
        track.observations.insert(0, Observation(row[:4].copy(), time))
        r_scale = self.r_scale_for_score(float(row[4]))
        if self.motion == STATIONARY:
            track.x[:4] = centre_size(row[:4])
        elif self.motion == AVERAGE_VELOCITY:
            track.x[:4] = centre_size(row[:4])
            track.x[2:4] = np.maximum(track.x[2:4], MIN_SIZE)
            track.x[4:] = average_velocity(track.observations, self.velocity_steps)
        elif self.replay_gaps and track.misses > 0:
            if not self.replay_gap(track, previous, track.observations[0], r_scale=r_scale):
                self.kalman_correct(track, centre_size(row[:4]), r_scale=r_scale)
        else:
            self.kalman_correct(track, centre_size(row[:4]), r_scale=r_scale)
        track.filter_at_last = (track.x.copy(), track.p.copy())
        track.misses = 0
        track.score = float(row[4])
        track.class_id = int(row[5])
        track.det_index = index
        track.hits += 1
        track.last_seen = time
        track.away = False
        if track.state == LOST or track.hits >= self.confirm_hits_for(int(row[5])):
            track.state = CONFIRMED

    def kalman_correct(self, track: Track, z: FloatArray, r_scale: float = 1.0) -> None:
        """Correct the filter with a measured ``[cx, cy, w, h]``."""
        track.x, track.p = update(track.x, track.p, z, self.r * r_scale * size_squared(track.x))
        track.x[2:4] = np.maximum(track.x[2:4], MIN_SIZE)

    def replay_gap(
        self, track: Track, previous: Observation, new: Observation, r_scale: float = 1.0
    ) -> bool:
        """Run the filter again over a gap, along the straight line between its two ends.

        Returns False, with the track left as it was, if the replayed state is not finite
        as float32. Otherwise the new box is applied and True is returned.
        """
        before = (track.x.copy(), track.p.copy())
        track.x, track.p = (value.copy() for value in track.filter_at_last)
        n = min(track.misses, MAX_REPLAY_STEPS)
        dt = (new.time - previous.time) / (n + 1)
        first, last = centre_size(previous.box), centre_size(new.box)
        for i in range(1, n + 1):
            self.predict_track(track, dt)
            self.kalman_correct(track, first + (last - first) * (i / (n + 1)))
        self.predict_track(track, dt)
        with np.errstate(over="ignore"):
            finite = bool(
                np.isfinite(track.x.astype(np.float32)).all()
                and np.isfinite(track.p.astype(np.float32)).all()
            )
        if not finite:
            track.x, track.p = before
            return False
        self.kalman_correct(track, last, r_scale=r_scale)
        return True

    def follow_oriented(self, track: Track, steps: int) -> None:
        """Put an oriented track on its latest observation with average velocity."""
        observations = track.observations
        k = min(steps, len(observations) - 1)
        new, old = observations[0], observations[k]
        to, frm = centre_size(new.box), centre_size(old.box)
        target = float(track.x[4])
        nw, nh, na = align_oriented(target, to[2], to[3], new.angle)
        ow, oh, oa = align_oriented(na, frm[2], frm[3], old.angle)
        to_vals = [to[0], to[1], nw, nh]
        from_vals = [frm[0], frm[1], ow, oh]
        time = new.time - old.time
        for i in range(4):
            pos = float(to_vals[i])
            track.x[i] = pos if i < 2 else max(pos, MIN_SIZE)
            track.x[5 + i] = 0.0 if k == 0 else (to_vals[i] - from_vals[i]) / time
        track.x[4] = na
        track.x[9] = 0.0 if k == 0 else (na - oa) / time
        clamp_sizes_oriented(track.x)

    def update_oriented_state(
        self, track: Track, z: FloatArray, align_to: float | None = None, r_scale: float = 1.0
    ) -> None:
        """Correct a five-coordinate filter with measurement ``z``."""
        if align_to is not None:
            w, h, aligned = align_oriented(align_to, z[2], z[3], z[4])
            z = np.array([z[0], z[1], w, h, aligned], dtype=np.float64)
        sw, sh = track.x[2], track.x[3]
        r = self.r * r_scale
        variance = np.array([r * sw * sw, r * sh * sh, r * sw * sw, r * sh * sh, r])
        track.x, track.p = update_5(track.x, track.p, z, variance)
        track.x[2:4] = np.maximum(track.x[2:4], MIN_SIZE)

    def kalman_correct_oriented(self, track: Track, z: FloatArray, r_scale: float = 1.0) -> None:
        """Correct an oriented filter with detection ``[cx, cy, w, h, angle]``."""
        self.update_oriented_state(track, z, align_to=float(track.x[4]), r_scale=r_scale)

    def replay_gap_oriented(
        self, track: Track, previous: Observation, new: Observation, r_scale: float = 1.0
    ) -> bool:
        """Oriented replay over a gap, along the straight line between its two ends."""
        before = (track.x.copy(), track.p.copy())
        target = float(track.x[4])
        track.x, track.p = (value.copy() for value in track.filter_at_last)
        n = min(track.misses, MAX_REPLAY_STEPS)
        dt = (new.time - previous.time) / (n + 1)
        first, last = centre_size(previous.box), centre_size(new.box)
        fw, fh, fa = align_oriented(target, first[2], first[3], previous.angle)
        lw, lh, la = align_oriented(target, last[2], last[3], new.angle)
        start_vals = np.array([first[0], first[1], fw, fh, fa], dtype=np.float64)
        end_vals = np.array([last[0], last[1], lw, lh, la], dtype=np.float64)
        steps = n + 1
        for i in range(1, steps + 1):
            self.predict_track_oriented(track, dt)
            if i == steps:
                break
            z = start_vals + (end_vals - start_vals) * (i / steps)
            self.update_oriented_state(track, z)
        with np.errstate(over="ignore"):
            finite = bool(
                np.isfinite(track.x.astype(np.float32)).all()
                and np.isfinite(track.p.astype(np.float32)).all()
            )
        if not finite:
            track.x, track.p = before
            return False
        self.kalman_correct_oriented(
            track,
            np.array([last[0], last[1], last[2], last[3], new.angle]),
            r_scale=r_scale,
        )
        return True

    def estimate_pan(self, camera: FloatArray | None, matched: set[int]) -> float:
        """Update and return the smoothed camera pan speed, in box heights per second."""
        dt = np.float32(self.last_dt)
        if camera is not None:
            heights = [
                np.float32(track.x[3])
                for t, track in enumerate(self.tracks)
                if t in matched and track.x[3] > 0.0
            ]
            if dt > np.float32(0.0) and heights:
                heights.sort()
                median = heights[len(heights) // 2]
                # The shift of the image centre: a zoom or roll about it is not a pan.
                assert self.image_size is not None
                middle = np.array(self.image_size) / 2
                shift = (camera[:2, :2] - np.eye(2)) @ middle + camera[:2, 2]
                speed = np.float32(
                    np.float32(np.hypot(np.float32(shift[0]), np.float32(shift[1])))
                    / np.float32(median * dt)
                )
            else:
                speed = np.float32(0.0)
        else:
            speed = np.float32(0.0)  # only the matrix tells a pan from moving objects
        clamped = np.float32(min(dt, np.float32(1.0)))
        f = np.float32(np.exp(np.float32(-clamped) / np.float32(self.reentry_pan_tau_s)))
        self.pan = float(
            np.float32(f * np.float32(self.pan) + np.float32(np.float32(1.0) - f) * speed)
        )
        return self.pan

    def outside_border(self, track: Track) -> bool:
        """Whether the track's box crosses the re-entry border."""
        assert self.image_size is not None
        width, height = self.image_size
        if self.oriented:
            x1, y1, x2, y2 = (float(v) for v in oriented_aabb(track.box5()))
        else:
            x1, y1, x2, y2 = (float(v) for v in track.box())
        side, top = self.reentry_margin * width, self.reentry_margin * height
        return bool(x1 < side or x2 > width - side or y1 < top or y2 > height - top)

    def drop_unmatched(
        self, matched: set[int], time: float, camera: FloatArray | None = None
    ) -> None:
        """Remove or mark as lost the tracks at positions not in ``matched``."""
        reentry_active = self.reentry_unseen_s > 0.0 and self.image_size is not None
        if reentry_active:
            self.estimate_pan(camera, matched)
        kept = []
        for t, track in enumerate(self.tracks):
            if t in matched:
                track.away = False
            else:
                if track.state == TENTATIVE:
                    continue
                track.state = LOST
                track.det_index = -1
                track.misses += 1
                if (
                    reentry_active
                    and not track.away
                    and self.pan >= self.reentry_min_pan
                    and self.outside_border(track)
                ):
                    track.away = True
                limit = self.unseen_limit(track)
                if limit == 0:
                    continue
                if time - track.last_seen > limit + TIME_MARGIN:
                    continue
            kept.append(track)
        self.tracks = kept

    def unseen_limit(self, track: Track) -> float:
        """How long this lost track may stay unseen, in seconds."""
        if track.away:
            return self.reentry_unseen_s
        if self.edge_margin > 0 and self.near_edge(track):
            return self.edge_unseen_for(track.class_id)
        return self.max_unseen_for(track.class_id)

    def expired(self, track: Track, time: float) -> bool:
        """Whether the track's time ran out before the frame at ``time``."""
        unseen = time - track.last_seen
        if unseen <= self.unseen_limit(track) + TIME_MARGIN:
            return False
        usual = math.inf
        if track.hits > 1:
            usual = (track.last_seen - track.start_time) / (track.hits - 1)
        if track.state == LOST:
            # An empty frame one usual interval before this one would have removed it.
            assert self.time is not None
            usual = min(usual, self.time - track.last_seen)
            return unseen - usual > self.unseen_limit(track) + TIME_MARGIN
        # It missed no frame, so only a stall of the stream ends it.
        return unseen > STALL_S and unseen > STALL_INTERVALS * usual

    def near_edge(self, track: Track) -> bool:
        """Whether the centre of ``o[0]`` is in the outer margin of the image."""
        assert self.image_size is not None
        width, height = self.image_size
        x, y = centre(track.observations[0].box)
        side, top = self.edge_margin * width, self.edge_margin * height
        return bool(x < side or width - x < side or y < top or height - y < top)

    def overlaps_track(self, row: FloatArray) -> bool:
        """Whether ``row`` overlaps a non-lost track more than ``new_track_max_iou``."""
        det_class = self.class_of(row)
        max_iou = self.new_track_max_iou_for(det_class)
        if self.oriented:
            det_box = row[:5].astype(np.float64)
            for track in self.tracks:
                if track.state == LOST:
                    continue
                if self.same_class and not self.classes_match(track.class_id, det_class):
                    continue
                track_box = np.array(
                    [track.x[0], track.x[1], track.x[2], track.x[3], track.x[4]],
                    dtype=np.float64,
                )
                if oriented_iou(track_box, det_box) > max_iou:
                    return True
            return False
        det_box = row[:4].astype(np.float32).astype(np.float64)
        for track in self.tracks:
            if track.state == LOST:
                continue
            if self.same_class and not self.classes_match(track.class_id, det_class):
                continue
            if box_iou32(track_box32(track), det_box) > max_iou:
                return True
        return False

    def start(self, row: FloatArray, index: int, time: float) -> None:
        """Start a track from an unmatched detection, if it passes TAI and there is room."""
        det_class = self.class_of(row)
        if self.new_track_max_iou_for(det_class) < 1.0 and self.overlaps_track(row):
            self.fired["new track suppressed"] += 1
            return
        if len(self.tracks) == self.max_tracks:
            lost = [track for track in self.tracks if track.state == LOST]
            if not lost:
                self.tracks_refused += 1
                return
            self.tracks.remove(min(lost, key=lambda track: (track.last_seen, track.id)))
            self.tracks_evicted += 1
        if self.oriented:
            cx, cy, w, h, angle = (float(v) for v in row[:5])
            w, h = max(w, MIN_SIZE), max(h, MIN_SIZE)
            angle = normalize_angle(angle)
            z = np.array([cx, cy, w, h, angle], dtype=np.float64)
            if self.motion == CONSTANT_VELOCITY:
                s2 = np.array([w * w, h * h, w * w, h * h, 1.0])
                x, p = initial_state_5(z, self.var_pos * s2, self.var_vel * s2)
            else:
                x, p = np.concatenate([z, np.zeros(5)]), np.zeros((10, 10))
            box = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float64)
            self.tracks.append(
                Track(
                    id=self.next_id,
                    x=x,
                    p=p,
                    state=CONFIRMED if self.confirm_hits_for(det_class) == 1 else TENTATIVE,
                    score=float(row[5]),
                    class_id=det_class,
                    det_index=index,
                    hits=1,
                    start_time=time,
                    last_seen=time,
                    observations=[Observation(box, time, angle)],
                    filter_at_last=(x.copy(), p.copy()),
                    vector=None if (own := self.vectors[index]) is None else own.copy(),
                    last_embedded=time if self.vectors[index] is not None else 0.0,
                    oriented=True,
                )
            )
            self.next_id += 1
            self.tracks_started += 1
            return
        z = centre_size(row[:4])
        if self.motion != STATIONARY:
            z[2:] = np.maximum(z[2:], MIN_SIZE)
        if self.motion == CONSTANT_VELOCITY:
            s2 = size_squared(z)
            x, p = initial_state(z, self.var_pos * s2, self.var_vel * s2)
        else:
            x, p = np.concatenate([z, np.zeros(4)]), np.zeros((8, 8))  # no covariance
        self.tracks.append(
            Track(
                id=self.next_id,
                x=x,
                p=p,
                state=CONFIRMED if self.confirm_hits_for(det_class) == 1 else TENTATIVE,
                score=float(row[4]),
                class_id=det_class,
                det_index=index,
                hits=1,
                start_time=time,
                last_seen=time,
                observations=[Observation(row[:4].copy(), time)],
                filter_at_last=(x.copy(), p.copy()),
                vector=None if (own := self.vectors[index]) is None else own.copy(),
                last_embedded=time if self.vectors[index] is not None else 0.0,
            )
        )
        self.next_id += 1
        self.tracks_started += 1

    def output(self, tracks: list[Track], time: float) -> tuple[Any, ...]:
        """New arrays, one row per track."""
        if self.oriented:
            boxes = np.array([t.box5() for t in tracks], dtype=np.float32).reshape(-1, 5)
        else:
            boxes = np.array([t.box() for t in tracks], dtype=np.float32).reshape(-1, 4)
        return (
            np.array([t.id for t in tracks], dtype=np.int64),
            boxes,
            np.array([t.score for t in tracks], dtype=np.float32),
            np.array([t.class_id for t in tracks], dtype=np.int32),
            np.array([t.det_index for t in tracks], dtype=np.int32),
            np.array([STATE_NUMBER[t.state] for t in tracks], dtype=np.uint8),
            np.array([time - t.start_time for t in tracks], dtype=np.float32),
            np.array([time - t.last_seen for t in tracks], dtype=np.float32),
        )

    def reset(self) -> None:
        """Remove all tracks and forget the time. Ids and stats continue."""
        self.tracks = []
        self.time = None
        self.kept = None
        self.dim = None
        self.pan = 0.0
        self.last_dt = 0.0

    def stats(self) -> tuple[int, int, int, int, int, int, int, int, int]:
        """Frames, skipped, invalid, ignored, started, evicted, refused, embedder calls.

        The last field is the number of embedded boxes.
        """
        return (
            self.frames,
            self.skipped_frames,
            self.invalid_boxes,
            self.ignored_boxes,
            self.tracks_started,
            self.tracks_evicted,
            self.tracks_refused,
            self.embedder_calls,
            self.embedded_boxes,
        )
