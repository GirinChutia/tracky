"""A whole tracker, written for reading and not for speed.

`ReferenceEngine` has the constructor and methods of ``tracky._core._Engine`` and
follows the same rules, in float64. It is what the Rust engine is compared with.
Each track has its own full 8x8 Kalman filter, and each stage builds its full
table of similarities.

Where float32 decides an outcome, it is used here too: score and similarity limits
(a score equal to a limit is not above it), the elapsed time, and the point where a
filter value counts as not finite.

It does not check the constructor's values, and it does not have the engine's
safeguard that holds a velocity variance at its lower bound against rounding.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from reference.assignment import best_matching
from reference.geometry import iou_matrix
from reference.kalman import initial_state, predict, update

FloatArray = NDArray[np.float64]

# Detection bits.
STRONG, WEAK = 1, 2
# Track state bits. The position of a bit is the state's number in the output.
TENTATIVE, CONFIRMED, LOST = 1, 2, 4
STATE_NUMBER = {TENTATIVE: 0, CONFIRMED: 1, LOST: 2}
# Similarity terms.
IOU, SCORE = 0, 1

MIN_SIZE = 0.01  # pixels
MAX_COORDINATE = 1e6  # pixels
MAX_CLASS = 2**24
TIME_MARGIN = 1e-6  # seconds, absorbs rounding of frame times


@dataclass
class Track:
    """One track. ``x`` is ``[cx, cy, w, h]`` and their velocities."""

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

    def box(self) -> FloatArray:
        """``[x1, y1, x2, y2]``."""
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def centre_size(box: FloatArray) -> FloatArray:
    """``[x1, y1, x2, y2]`` as ``[cx, cy, w, h]``."""
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])


def size_squared(x: FloatArray) -> FloatArray:
    """``[w, h, w, h]`` squared: what the noise of ``cx, cy, w, h`` is relative to."""
    w, h = x[2], x[3]
    return np.array([w * w, h * h, w * w, h * h])


def is_valid(row: FloatArray) -> bool:
    """Whether a detection ``[x1, y1, x2, y2, score, class]`` can be used."""
    x1, y1, x2, y2, score, class_id = row
    return bool(
        np.isfinite(row).all()
        and x2 > x1
        and y2 > y1
        and np.abs(row[:4]).max() <= MAX_COORDINATE
        and 0 <= score <= 1
        and class_id == int(class_id)
        and abs(class_id) <= MAX_CLASS
    )


def invalid_message(index: int, row: NDArray[np.float32]) -> str:
    """The error for the first invalid detection."""
    x1, y1, x2, y2 = row[:4]
    finite_box = np.isfinite(row[:4]).all() and np.abs(row[:4]).max() <= MAX_COORDINATE
    if finite_box and x2 > x1 and y2 > y1:
        what, values = "detection", row.tolist()
    else:
        what, values = "box", row[:4].tolist()
    return (
        f"dets[{index}] is not a valid {what}: {values}. "
        "Use Tracker(..., invalid='drop') to ignore such boxes"
    )


class ReferenceEngine:
    """The engine of one video stream. See ``tracky._core._Engine``."""

    def __init__(
        self,
        *,
        strong: float,
        weak: float,
        new_track: float,
        motion: tuple[float, float, float, float, float],
        stages: list[tuple[int, int, list[tuple[int, float]], float]],
        confirm_hits: int,
        max_unseen_s: float,
        max_tracks: int,
        same_class: bool,
        include: int,
        drop_invalid: bool,
        skip_bad_time: bool,
    ) -> None:
        """Start with no tracks and no time."""
        self.strong = float(np.float32(strong))
        self.weak = float(np.float32(weak))
        self.new_track = float(np.float32(new_track))
        # Standard deviations in box sizes, used as variances.
        q_pos, q_vel, r, var_pos, var_vel = (value**2 for value in motion)
        self.q_pos, self.q_vel, self.r = q_pos, q_vel, r
        self.var_pos, self.var_vel = var_pos, var_vel
        self.stages = stages
        self.confirm_hits = confirm_hits
        self.max_unseen_s = max_unseen_s
        self.max_tracks = max_tracks
        self.same_class = same_class
        self.include = include
        self.drop_invalid = drop_invalid
        self.skip_bad_time = skip_bad_time

        self.tracks: list[Track] = []  # always in id order
        self.time: float | None = None
        self.next_id = 1
        self.frames = 0
        self.skipped_frames = 0
        self.invalid_boxes = 0
        self.ignored_boxes = 0
        self.tracks_started = 0
        self.tracks_evicted = 0
        self.tracks_refused = 0

    def update(self, dets: NDArray[np.float32], time: float) -> tuple[Any, ...]:
        """Track one frame of ``dets [N, 6]`` at ``time`` seconds."""
        # Every check comes before any change.
        if not self.check_time(dets, time):
            self.skipped_frames += 1
            return self.output([], time)
        rows = dets.astype(np.float64)
        valid = [is_valid(row) for row in rows]
        if not all(valid) and not self.drop_invalid:
            first = valid.index(False)
            raise ValueError(invalid_message(first, dets[first]))

        # The frame is accepted.
        self.frames += 1
        self.invalid_boxes += valid.count(False)
        if self.time is not None:
            with np.errstate(over="ignore"):  # a huge gap is infinite in float32
                dt = float(np.float32(time - self.time))
            self.move(dt)
        self.time = time

        level = self.split(rows, valid)
        matches = self.match(rows, level)
        for t, i in matches.items():
            self.correct(self.tracks[t], rows[i], i, time)
        self.drop_unmatched(set(matches), time)
        used = set(matches.values())
        for i in sorted(level):
            if i not in used and level[i] == STRONG and rows[i, 4] > self.new_track:
                self.start(rows[i], i, time)

        wanted = CONFIRMED | self.include
        return self.output([t for t in self.tracks if t.state & wanted], time)

    def check_time(self, dets: NDArray[np.float32], time: float) -> bool:
        """Check the shape and the time. False means: skip this frame."""
        if dets.dtype != np.float32:
            raise TypeError(f"dets must be float32, got {dets.dtype}")
        if dets.ndim != 2 or dets.shape[1] != 6:
            raise ValueError(f"dets must have shape [N, 6], got {dets.shape}")
        if not math.isfinite(time):
            raise ValueError(f"timestamp must be finite, got {time}")
        if self.time is not None and time <= self.time:
            if not self.skip_bad_time:
                raise ValueError(
                    f"timestamp {time} is not after the previous frame at {self.time}. "
                    "Use Tracker(..., on_bad_time='skip') to skip such frames"
                )
            return False
        return True

    def split(self, rows: FloatArray, valid: list[bool]) -> dict[int, int]:
        """``{input row: STRONG or WEAK}`` for the valid detections that are not ignored."""
        level: dict[int, int] = {}
        for i, row in enumerate(rows):
            if not valid[i]:
                continue
            if row[4] > self.strong:
                level[i] = STRONG
            elif row[4] > self.weak:
                level[i] = WEAK
            else:
                self.ignored_boxes += 1
        return level

    def move(self, dt: float) -> None:
        """Predict every track and remove those that stopped being usable."""
        usable = []
        for track in self.tracks:
            s2 = size_squared(track.x)  # the sizes before this step
            with np.errstate(all="ignore"):
                track.x, track.p = predict(track.x, track.p, dt, self.q_pos * s2, self.q_vel * s2)
                # A size stops at the minimum and stops shrinking.
                for size in (2, 3):
                    if track.x[size] < MIN_SIZE:
                        track.x[size] = MIN_SIZE
                        track.x[size + 4] = max(track.x[size + 4], 0.0)
                finite = bool(
                    np.isfinite(track.x.astype(np.float32)).all()
                    and np.isfinite(track.p.astype(np.float32)).all()
                )
            if finite and np.abs(track.box()).max() <= MAX_COORDINATE:
                usable.append(track)
        self.tracks = usable

    def match(self, rows: FloatArray, level: dict[int, int]) -> dict[int, int]:
        """Run the stages. Returns ``{track position: detection row}``.

        No track changes here, so each stage sees the states of the start of the frame.
        """
        matches: dict[int, int] = {}
        for dets_bits, state_bits, terms, min_similarity in self.stages:
            tracks = [
                t
                for t, track in enumerate(self.tracks)
                if t not in matches and track.state & state_bits
            ]
            used = set(matches.values())
            dets = [i for i in sorted(level) if i not in used and level[i] & dets_bits]
            similarity = self.similarity(tracks, rows, dets, terms)
            allowed = similarity > float(np.float32(min_similarity))
            if self.same_class:
                for a, t in enumerate(tracks):
                    for b, i in enumerate(dets):
                        allowed[a, b] &= self.tracks[t].class_id == int(rows[i, 5])
            # The largest sum of similarities over allowed pairs.
            for a, b in best_matching(np.where(allowed, similarity, 0.0)):
                matches[tracks[a]] = dets[b]
        return matches

    def similarity(
        self,
        tracks: list[int],
        rows: FloatArray,
        dets: list[int],
        terms: list[tuple[int, float]],
    ) -> FloatArray:
        """The product of the terms for every pair, as ``[tracks, dets]``."""
        boxes = np.array([self.tracks[t].box() for t in tracks]).reshape(-1, 4)
        result = np.ones((len(tracks), len(dets)))
        for kind, buffer in terms:
            if kind == IOU:
                result *= iou_matrix(boxes, rows[dets, :4], buffer)
            else:
                assert kind == SCORE
                result *= rows[dets, 4]
        return result

    def correct(self, track: Track, row: FloatArray, index: int, time: float) -> None:
        """Apply a matched detection to a track."""
        z = centre_size(row[:4])
        track.x, track.p = update(track.x, track.p, z, self.r * size_squared(track.x))
        track.x[2:4] = np.maximum(track.x[2:4], MIN_SIZE)
        track.score = float(row[4])
        track.class_id = int(row[5])
        track.det_index = index
        track.hits += 1
        track.last_seen = time
        if track.state == LOST or track.hits >= self.confirm_hits:
            track.state = CONFIRMED

    def drop_unmatched(self, matched: set[int], time: float) -> None:
        """Remove or mark as lost the tracks at positions not in ``matched``."""
        kept = []
        for t, track in enumerate(self.tracks):
            if t not in matched:
                if track.state == TENTATIVE:
                    continue
                track.state = LOST
                track.det_index = -1
                if self.max_unseen_s == 0:
                    continue
                if time - track.last_seen > self.max_unseen_s + TIME_MARGIN:
                    continue
            kept.append(track)
        self.tracks = kept

    def start(self, row: FloatArray, index: int, time: float) -> None:
        """Start a track from an unmatched detection, if there is room."""
        if len(self.tracks) == self.max_tracks:
            lost = [track for track in self.tracks if track.state == LOST]
            if not lost:
                self.tracks_refused += 1
                return
            self.tracks.remove(min(lost, key=lambda track: (track.last_seen, track.id)))
            self.tracks_evicted += 1
        z = centre_size(row[:4])
        z[2:] = np.maximum(z[2:], MIN_SIZE)
        s2 = size_squared(z)
        x, p = initial_state(z, self.var_pos * s2, self.var_vel * s2)
        self.tracks.append(
            Track(
                id=self.next_id,
                x=x,
                p=p,
                state=CONFIRMED if self.confirm_hits == 1 else TENTATIVE,
                score=float(row[4]),
                class_id=int(row[5]),
                det_index=index,
                hits=1,
                start_time=time,
                last_seen=time,
            )
        )
        self.next_id += 1
        self.tracks_started += 1

    def output(self, tracks: list[Track], time: float) -> tuple[Any, ...]:
        """New arrays, one row per track."""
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

    def stats(self) -> tuple[int, int, int, int, int, int, int]:
        """Frames, skipped, invalid, ignored, started, evicted and refused."""
        return (
            self.frames,
            self.skipped_frames,
            self.invalid_boxes,
            self.ignored_boxes,
            self.tracks_started,
            self.tracks_evicted,
            self.tracks_refused,
        )
