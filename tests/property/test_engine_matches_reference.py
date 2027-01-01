"""The Rust engine gives the same tracks as ``ReferenceEngine`` on random input.

Each scene is a random config and a short random video, fully determined by its
seed. Ids, ``det_index``, states, classes, scores, counters and the frames that
are rejected must be equal. Ages and unseen times must agree within `TIME_ATOL`
and boxes within `box_tolerance`.

About half of the configs use only the blocks of ``sort`` and ``bytetrack``. The
others mix in every block of ``docs/decisions/0003-motion-trackers.md``. In the
videos, objects vanish for some frames and come back, and leave the image.

Boxes of matched tracks agree to under 0.1 px in normal video. A lost track is
extrapolated from its float32 velocity, so its difference grows with the time it
has been unseen.

A scene ends with the first frame that follows a gap of more than `LONG_GAP`
seconds. That frame is compared, but later ones are not: the prior variance is
then so large that the float32 correction loses most of its digits, and boxes,
and with them ids, can come to differ from the float64 reference. Process noise
soon repairs that. Without any (some configs have none) it never does, and a few
seconds are enough: matched boxes then came to differ by 2.6 % of their size,
against 0.02 % with `NOISELESS_GAP`.

The engine works in float32 and the reference in float64, so now and then two
matchings are equally good to within float32 rounding, or a similarity is that
close to ``min_similarity``, and the two decide differently. That is accepted
only if `prove_tie` shows it from the reference's own similarities. The scene
then stops, because the two states differ from there on, and only a small share
of scenes may end this way.

About a third of the scenes use appearance. Their detections carry embeddings: close to the
look of their object, equal to it, zero (no embedding) or opposite to it. The scenes also send
embeddings that are refused: missing, the wrong number of rows, the wrong width, or not finite.
The appearance memory of every track is compared with the reference's after each frame.

About a third of the scenes have a moving camera. Each call then moves the objects of the
video with a random pan, zoom, turn or sometimes shear, and passes the matrix from the
previous accepted call to this one, as ``camera=``. Some calls pass ``None`` (and the
camera stays), some pass a matrix that is not allowed. Skipped frames keep their matrices,
and a refused call does not count, so the matrix of the next call also covers the motion of
the refused one. Other scenes pass ``None`` on every call.

About a third of the scenes fade lost tracks, with `fade_s` and `fade_to` drawn from their own
generator. The report counts the scenes where fading changes the output: a twin reference
without fading runs beside the faded one, and the first frame where the two differ is counted.

About half the scenes use Track-Aware Initialization, with `new_track_max_iou` drawn from its
own generator. The others keep the value at 1.0, where suppression is off.

Environment variables:

- ``TRACKY_PROPERTY_SECONDS``: how long to run, default 10.
- ``TRACKY_PROPERTY_SEED``: which set of scenes to run, default 0.
- ``TRACKY_PROPERTY_SCENE``: run only this scene, to replay a failure.
"""

import math
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import pytest
from numpy.typing import NDArray

from reference.assignment import best_matching
from reference.geometry import bbsi_matrix, iou_matrix
from reference.tracker import (
    APPEARANCE,
    APPEARANCE_BONUS,
    APPEARANCE_FLOOR,
    AVERAGE_VELOCITY,
    BBSI,
    CONFIDENCE,
    CONSTANT_VELOCITY,
    DIRECTION,
    HEIGHT_OVERLAP,
    IOU,
    IOU_LAST_SEEN,
    LOST,
    MAHALANOBIS,
    SCORE,
    SHAPE,
    ReferenceEngine,
    Stage,
    Track,
    centre_size,
    size_squared,
)
from tracky import _core, presets
from tracky.tracker import _engine_arguments

FloatArray = NDArray[np.float64]
CameraArgument = NDArray[np.float64] | None

SECONDS = float(os.environ.get("TRACKY_PROPERTY_SECONDS", "10"))
SEED = int(os.environ.get("TRACKY_PROPERTY_SEED", "0"))
SCENE = os.environ.get("TRACKY_PROPERTY_SCENE")

FRAMES = 40
CAMERA_SHARE = 1 / 3  # of scenes with a moving camera
APPEARANCE_SHARE = 1 / 3  # of scenes with embeddings
FADE_SHARE = 1 / 3  # of scenes that fade lost tracks
MEMORY_TOLERANCE = 1e-4  # of an appearance memory; float32 against float64 over a scene
CAMERA_CALLS = ("move", "none", "invalid")
CAMERA_WEIGHTS = (0.75, 0.1, 0.15)
ALL_HIDDEN_STATES = 5  # tentative and lost, so that every track is returned
TIME_ATOL = 1e-6  # seconds; both sides round the same float64 difference
# The same for every motion model. `Stationary` gives back the detection. The velocity
# of `AverageVelocity` is a difference of two float32 detections over the time between
# them; its rounding grows with the time unseen, like that of the filter's velocity, and
# `BOX_DRIFT` covers it. A replayed gap ends in a matched box, held to the same bound
# as any other.
BOX_ATOL = 0.25  # pixels
BOX_RTOL = 1e-5  # of the largest coordinate; float32 keeps about 7 digits
BOX_DRIFT = 0.2  # pixels per second that a track has been unseen
LONG_GAP = 10.0  # seconds
NOISELESS_GAP = 1.0  # seconds, for configs without process noise
TIE_TOLERANCE = 1e-5  # in similarity, which is 0 to 1
EPS32 = float(np.finfo(np.float32).eps) / 2  # unit roundoff of float32: 2**-24
MAX_TIE_SHARE = 0.005  # of scenes; about 1 in 2,500 is usual
MIN_TIES_ALLOWED = 2  # so that a short run does not fail on bad luck
FIELDS = ("ids", "boxes", "scores", "class_ids", "det_index", "states", "age_s", "unseen_s")
EXACT = ("ids", "scores", "class_ids", "det_index", "states")

Output = tuple[NDArray[Any], ...]


class StageLog(NamedTuple):
    """What one stage of the reference decided from."""

    ids: list[int]
    dets: list[int]
    similarity: NDArray[np.float64]  # [tracks, dets], decides which pairs are allowed
    values: NDArray[np.float64]  # [tracks, dets], what the assignment adds up
    minimum: float
    track_class: list[int]
    det_class: list[int]
    # [tracks, dets], pairs whose overlap float32 may see as none, see `float32_bound`.
    # None where the stage has no BBSI.
    uncertain: NDArray[np.bool_] | None = None


class LoggingReference(ReferenceEngine):
    """Keeps the values of every stage of the latest frame."""

    log: list[StageLog]

    def adjusted(
        self,
        tracks: list[int],
        rows: NDArray[np.float64],
        dets: list[int],
        similarity: NDArray[np.float64],
        prefer: list[tuple[int, float, float, float]],
        *,
        before: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """The reference's adjusted values, logged.

        They are the final values, after every preference, which is what the assignment adds up.
        """
        values = super().adjusted(tracks, rows, dets, similarity, prefer, before=before)
        number = len(self.log)
        bbsi = any(kind == BBSI for kind, _ in self.stages[number][2])
        self.log.append(
            StageLog(
                [self.tracks[t].id for t in tracks],
                list(dets),
                similarity.copy(),
                values.copy(),
                self.limits.min_similarity[number],
                [self.tracks[t].class_id for t in tracks],
                [int(rows[i, 5]) for i in dets],
                self.uncertain_pairs(tracks, rows, dets) if bbsi else None,
            )
        )
        return values

    def uncertain_pairs(
        self, tracks: list[int], rows: NDArray[np.float64], dets: list[int]
    ) -> NDArray[np.bool_]:
        """Pairs whose overlap in x or y is within `float32_bound` of none, as ``[tracks, dets]``.

        Only one of the two overlaps can be near 0 here; the other must not be below -bound. A pair
        with an overlap clearly below 0 is not a candidate of the engine either, and one with both
        clearly above it is.
        """
        out = np.zeros((len(tracks), len(dets)), dtype=bool)
        for a, t in enumerate(tracks):
            track = self.tracks[t]
            bound = float32_bound(self, track)
            box = track.box()
            for b, i in enumerate(dets):
                x1, y1, x2, y2 = rows[i, :4]
                across = min(box[2], x2) - max(box[0], x1)
                down = min(box[3], y2) - max(box[1], y1)
                out[a, b] = -bound < min(across, down) <= bound
        return out


def random_stage(rng: np.random.Generator, new: bool, appearance: bool) -> Stage:
    """One matching stage.

    The new blocks only if ``new``, and appearance preferences only if ``appearance``.
    """
    kinds = [0, 2, 3, 4] if new and appearance else [0, 2, 3] if new else [0]
    kind = int(rng.choice(kinds))
    buffer = 0.0 if kind in (3, 4) else float(rng.choice([0, 0, 0.1, 0.5, 2.0]))
    terms = [(kind, buffer)] + [(1, 0.0)] * int(rng.integers(0, 3))
    if new and kind != APPEARANCE and rng.random() < 0.5:
        terms.append((HEIGHT_OVERLAP, 0.0))
    rng.shuffle(terms)
    minimum = float(rng.choice([0, 0.1, 0.2, 0.5, 0.9]))
    if kind == 3:
        minimum = float(rng.choice([1 / 3, 0.4, 0.5, 0.7, 0.9]))
    step = 0.0
    prefer: list[tuple[int, float, float, float]] = []
    if new and rng.random() < 0.4:
        step = float(rng.choice([-1.0, -0.2, -0.05, 0.05, 0.2, 1.0]))
    if new and rng.random() < 0.7:
        per_radian = float(rng.choice([0.0, 0.2, 0.2, 1.0, 10.0]))
        min_shift = float(rng.choice([0, 0.05, 0.1, 0.25, 1]))
        steps = float(rng.choice([1, 2, 3, 3, 5, 30]))
        prefer.append((DIRECTION, per_radian, steps, min_shift))
    if new and rng.random() < 0.5:
        weight = float(rng.choice([0.0, 0.2, 0.5, 1.0]))
        prefer.append((CONFIDENCE, weight, 0.0, 0.0))
    if new and rng.random() < 0.5:
        weight = float(rng.choice([0.0, 0.25, 0.5, 1.0]))
        prefer.append((SHAPE, weight, 0.0, 0.0))
    if new and rng.random() < 0.5:
        weight = float(rng.choice([0.0, 0.25, 0.5, 1.0, 2.0]))
        prefer.append((MAHALANOBIS, weight, 0.0, 0.0))
    if appearance and kind != APPEARANCE:
        if rng.random() < 0.6:
            distance = float(rng.choice([0.05, 0.25, 0.5, 1.0, 2.0]))
            minimum_iou = float(rng.choice([0.0, 0.2, 0.5, 0.7]))
            prefer.append((APPEARANCE_FLOOR, distance, minimum_iou, 0.0))
        if rng.random() < 0.6:
            weight = float(rng.choice([0.0, 0.75, 3.0]))
            boost = float(rng.choice([0.0, 0.5, 2.0]))
            prefer.append((APPEARANCE_BONUS, weight, boost, 0.0))
    # Often every state, so that lost tracks come back.
    tracks = 7 if rng.random() < 0.5 else int(rng.integers(1, 8))
    return (
        int(rng.integers(1, 4)),
        tracks,
        [(int(term), float(value)) for term, value in terms],
        minimum,
        step,
        prefer,
    )


def fading(seed: int) -> dict[str, float]:
    """``fade_s`` and ``fade_to`` of a scene. Their own generator, so other scenes do not change.

    Fading is off, with ``fade_s`` 0, in all but `FADE_SHARE` of the scenes. A very small
    ``fade_s`` makes every lost track's factor the floor at once.
    """
    rng = np.random.default_rng([seed, 5])
    if rng.random() >= FADE_SHARE:
        return {"fade_s": 0.0, "fade_to": 0.5}
    seconds = float(rng.choice([1e-6, 0.01, 0.1, 0.4, 1.0, 1.0, 3.0, 30.0]))
    floor = float(rng.choice([0.0, 0.2, 0.5, 0.5, 0.9, 1.0]))
    return {"fade_s": seconds, "fade_to": floor}


def track_aware(seed: int) -> dict[str, float]:
    """``new_track_max_iou`` of a scene. Its own generator, so other scenes do not change.

    Half the scenes turn suppression off with 1.0; the others use one of a few thresholds
    small enough that overlapping detections and tracks exercise suppression often.
    """
    rng = np.random.default_rng([seed, 6])
    if rng.random() < 0.5:
        return {"new_track_max_iou": 1.0}
    return {"new_track_max_iou": float(rng.choice([0.05, 0.2, 0.5, 0.8]))}


def random_config(rng: np.random.Generator, width: float, appearance: bool) -> dict[str, Any]:
    """Keyword arguments of an engine that accepts them, for a ``width`` square image.

    With ``appearance``, at least one stage prefers an appearance floor or bonus, so the
    memory is used.
    """
    new = rng.random() < 0.5
    strong = rng.uniform(0.3, 0.8)
    weak = rng.choice([strong, rng.uniform(0, strong)])
    stages = [random_stage(rng, new, appearance) for _ in range(rng.integers(1, 4))]
    if appearance and not any(
        any(kind == APPEARANCE for kind, _ in stage[2])
        or any(kind in (APPEARANCE_FLOOR, APPEARANCE_BONUS) for kind, *_ in stage[5])
        for stage in stages
    ):
        # Keep at least one appearance preference so the memory is used.
        first = stages[0]
        stages[0] = (*first[:5], [*first[5], (APPEARANCE_FLOOR, 0.25, 0.5, 0.0)])
    noise = np.array([0.35, 0.75, 0.05, 0.05, 1.0])  # the defaults
    if rng.random() < 0.5:
        noise *= np.exp(rng.uniform(-2, 1.5, 5))
    if rng.random() < 0.05:  # a filter without process noise
        noise[: rng.integers(1, 3)] = 0
    motion: tuple[int, list[float]] = (0, noise.tolist())
    replay_gaps = False
    strong_step = new_track_step = edge_margin = 0.0
    edge_unseen_s = 1.0
    if new:
        kind = int(rng.choice([0, 1, 2], p=[0.5, 0.3, 0.2]))
        if kind == 0:
            replay_gaps = bool(rng.random() < 0.7)
        elif kind == 1:
            motion = (1, [float(rng.choice([1, 2, 3, 5, 30]))])
        else:
            motion = (2, [])
        if rng.random() < 0.5:
            strong_step = float(rng.choice([-1.0, -0.1, 0.0, 0.1, 1.0]))
            new_track_step = float(rng.choice([-1.0, -0.1, 0.0, 0.1, 1.0]))
        if rng.random() < 0.5:
            edge_margin = float(rng.choice([0.05, 0.1, 0.25, 0.49]))
            edge_unseen_s = float(rng.choice([0, 1 / 30, 0.1, 0.7, 1, 100]))
    if motion[0] != CONSTANT_VELOCITY:
        # Mahalanobis needs the Kalman filter's position variance.
        stages = [(*stage[:5], [p for p in stage[5] if p[0] != MAHALANOBIS]) for stage in stages]
    new_track = rng.choice([strong, min(1.0, strong + 0.1), 1.0 - 0.3 * rng.random()])
    if not (strong_step or new_track_step):
        new_track = max(new_track, strong)  # it may only be below with a step
    memory = None
    if appearance:
        memory = (float(rng.choice([0.0, 0.5, 0.9, 0.95, 1.0])), bool(rng.integers(2)))
    return {
        "strong": float(strong),
        "weak": float(weak),
        "new_track": float(new_track),
        "strong_per_tenfold": strong_step,
        "new_track_per_tenfold": new_track_step,
        "motion": motion,
        "replay_gaps": replay_gaps,
        "stages": stages,
        # Weighted towards tracks that live long enough to vanish and come back.
        "confirm_hits": int(rng.choice([1, 1, 2, 3, 4])),
        "max_unseen_s": float(rng.choice([0, 1 / 30, 0.1, 0.5, 0.5, 1, 1, 100, 100])),
        # Kept small: the reference's matching in pure Python is cubic in this.
        "max_tracks": int(rng.choice([1, 3, 8, 40, 40, 40])),
        "same_class": bool(rng.integers(2)),
        "include": int(rng.choice([0, 1, 4, 5])),
        "drop_invalid": bool(rng.integers(2)),
        "skip_bad_time": bool(rng.integers(2)),
        "edge_margin": edge_margin,
        "edge_unseen_s": edge_unseen_s,
        "image_size": (width, width) if edge_margin > 0 or rng.random() < 0.1 else None,
        "appearance": memory,
        # Filled in by `track_aware` and `class_settings`, each with its own generator.
        "new_track_max_iou": 1.0,
        "per_class": [],
        "class_groups": [],
    }


def class_settings(seed: int, config: dict[str, Any]) -> dict[str, Any]:
    """``per_class`` and ``class_groups`` of a scene, from their own generator.

    Class IDs 0, 1 and 2 are the classes of the video. Overrides are chosen to satisfy
    the config's effective score order, so every scene is accepted by the plan.
    """
    rng = np.random.default_rng([seed, 7])
    per_class: list[Any] = []
    if rng.random() < 0.65:
        count = 1 if rng.random() < 0.55 else 2
        classes = sorted(int(c) for c in rng.choice(np.arange(3), size=count, replace=False))
        strong = float(config["strong"])
        weak = float(config["weak"])
        new_track = float(config["new_track"])
        scaled = config["strong_per_tenfold"] != 0.0 or config["new_track_per_tenfold"] != 0.0
        for class_id in classes:
            strong_o = weak_o = new_o = None
            if rng.random() < 0.55:
                strong_eff = strong
                if rng.random() < 0.5:
                    strong_o = float(rng.uniform(0.2, 0.85))
                    strong_eff = strong_o
                if weak <= strong_eff and rng.random() < 0.5:
                    weak_o = None
                else:
                    weak_o = float(rng.uniform(0.0, strong_eff))
                if scaled and rng.random() < 0.2:
                    new_o = float(rng.uniform(0.0, 1.0))
                elif new_track >= strong_eff and rng.random() < 0.5:
                    new_o = None
                else:
                    new_o = float(rng.uniform(strong_eff, 1.0))
            confirm_hits = int(rng.choice([1, 2, 3, 4])) if rng.random() < 0.45 else None
            max_unseen = (
                float(rng.choice([0.0, 1 / 30, 0.1, 0.3, 1.0, 5.0, 100.0]))
                if rng.random() < 0.45
                else None
            )
            edge_unseen = float(rng.choice([0.0, 0.1, 0.7, 100.0])) if rng.random() < 0.35 else None
            fade_s = float(rng.choice([0.0, 0.05, 0.5, 1.0, 10.0])) if rng.random() < 0.4 else None
            fade_to = float(rng.choice([0.0, 0.2, 0.5, 1.0])) if rng.random() < 0.4 else None
            max_iou = float(rng.choice([0.05, 0.5, 1.0])) if rng.random() < 0.4 else None
            if (
                strong_o is None
                and weak_o is None
                and new_o is None
                and confirm_hits is None
                and max_unseen is None
                and edge_unseen is None
                and fade_s is None
                and fade_to is None
                and max_iou is None
            ):
                max_unseen = float(rng.choice([0.0, 0.5, 2.0]))
            per_class.append(
                (
                    class_id,
                    strong_o,
                    weak_o,
                    new_o,
                    confirm_hits,
                    max_unseen,
                    edge_unseen,
                    fade_s,
                    fade_to,
                    max_iou,
                )
            )
    class_groups: list[list[int]] = []
    if config["same_class"] and rng.random() < 0.45:
        groups = [[0, 1], [1, 2], [0, 2], [0, 1, 2]]
        class_groups = [groups[int(rng.integers(len(groups)))]]
    return {"per_class": per_class, "class_groups": class_groups}


class Video:
    """Random objects that move at constant speed, seen through a poor detector.

    An object is not seen while its centre is outside the image, ``width`` pixels
    square, and now and then for several frames in a row. Outside, it may turn back.

    With ``dim`` above 0 every object also has a look, a unit vector. Each of its
    detections carries an embedding that is close to the look (most often), equal to it,
    zero (no embedding), or opposite to it. A false positive has some other look.
    """

    def __init__(self, rng: np.random.Generator, dim: int = 0) -> None:
        """Place the objects."""
        self.rng = rng
        n = int(rng.integers(1, 16))
        self.width = float(rng.choice([200, 600, 1500]))
        self.position = rng.uniform(0, self.width, (n, 2))
        self.velocity = rng.normal(0, 60, (n, 2))
        self.size = rng.uniform(15, 120, (n, 2))
        self.class_id = rng.integers(0, 3, n)
        self.hidden = np.zeros(n, dtype=np.int64)  # frames for which an object stays unseen
        self.time = float(rng.choice([0.0, 1.7e9, -50.0]))
        self.huge_steps = rng.random() < 0.1
        self.renew(dim)

    def renew(self, dim: int) -> None:
        """Give the objects looks of ``dim`` numbers each, or none for 0.

        In some scenes the embeddings are exactly the look or exactly its opposite, so that
        a memory can cancel to length 0 (it is then kept).
        """
        self.dim = dim
        self.looks: FloatArray = np.zeros((len(self.position), 0))
        self.exact = False
        if dim:
            looks = self.rng.normal(size=(len(self.position), dim))
            self.looks = looks / np.linalg.norm(looks, axis=1, keepdims=True)
            # Two tracks of one object can share an exact look, and then the floor is exactly
            # 1 for both. Such ties are real, not rounding, so few scenes are this way.
            self.exact = bool(self.rng.random() < 0.1)
        self.counts: Counter[str] = Counter()

    def move(self, motion: FloatArray) -> None:
        """Move the objects as a camera move shows them.

        Positions move by the whole matrix, velocities and sizes by its linear part, and
        sizes by the stretch of each column.
        """
        linear, shift = motion[:2, :2], motion[:2, 2]
        self.position = self.position @ linear.T + shift
        self.velocity = self.velocity @ linear.T
        self.size = self.size * np.linalg.norm(linear, axis=0)

    def embeddings(self, owners: NDArray[np.int64]) -> FloatArray:
        """One embedding per detection, for the object it shows, or -1 for a false positive."""
        rng = self.rng
        rows = np.zeros((len(owners), self.dim))
        for k, owner in enumerate(owners):
            if owner < 0:
                rows[k] = rng.normal(size=self.dim)
                continue
            look = self.looks[owner]
            kind = rng.random()
            if self.exact:
                row = look if kind < 0.5 else -look
                self.counts[
                    "embedding: exactly the look" if kind < 0.5 else "embedding: opposite"
                ] += 1
            elif kind < 0.7:
                row = look + rng.normal(0, 0.05, self.dim)
                self.counts["embedding: close to the look"] += 1
            elif kind < 0.8:
                row = look
                self.counts["embedding: exactly the look"] += 1
            elif kind < 0.9:
                row = np.zeros(self.dim)
                self.counts["embedding: zero row"] += 1
            else:
                row = -look
                self.counts["embedding: opposite"] += 1
            rows[k] = row * rng.uniform(0.5, 3)  # any length: the engine scales it
        return rows

    def frame(self) -> tuple[NDArray[np.float32], float, NDArray[np.float32] | None]:
        """The next frame: detections ``[N, 6]``, its time, which may be bad, and embeddings.

        The embeddings are ``[N, dim]``, or None without appearance.
        """
        rng = self.rng
        steps = [1 / 30, 1 / 30, 0.1, rng.uniform(0, 0.3), 0.0, -1.0, 8.0, np.nan, np.inf]
        odds = [0.5, 0.2, 0.1, 0.1, 0.03, 0.02, 0.04, 0.005, 0.005]
        step = float(rng.choice(steps, p=odds))
        if self.huge_steps and rng.random() < 0.1:
            step = float(rng.choice([100.0, 3600.0, 1e6, 1e12]))
        timestamp = self.time + step
        if np.isfinite(step) and step > 0:
            self.position += self.velocity * min(step, 1.0)
            self.time = timestamp

        outside = ((self.position < 0) | (self.position > self.width)).any(axis=1)
        turns = outside & (rng.random(len(outside)) < 0.05)
        inward = np.sign(self.width / 2 - self.position) * np.abs(self.velocity)
        self.velocity = np.where(turns[:, None], inward, self.velocity)

        self.hidden = np.maximum(self.hidden - 1, 0)
        vanishes = rng.random(len(self.size)) < 0.04
        self.hidden[vanishes] = rng.integers(2, 9, vanishes.sum())

        seen = (rng.random(len(self.size)) < 0.9) & (self.hidden == 0) & ~outside
        owners = np.flatnonzero(seen)
        centre = self.position[seen] + rng.normal(0, 1.5, (seen.sum(), 2))
        half = self.size[seen] / 2
        flicker = rng.random(seen.sum()) < 0.05
        class_id = np.where(flicker, rng.integers(0, 3, seen.sum()), self.class_id[seen])
        score = rng.random(seen.sum()) ** 0.5
        dets = np.c_[centre - half, centre + half, score, class_id]
        if rng.random() < 0.2:  # a false positive
            corner = rng.uniform(0, self.width, 2)
            false = np.r_[corner, corner + rng.uniform(1, 100, 2), rng.random(), rng.integers(3)]
            dets = np.vstack([dets, false])
            owners = np.r_[owners, -1]
            self.counts["false positive"] += 1
        if rng.random() < 0.08 and len(dets):  # usually makes a row invalid
            bad = [np.nan, np.inf, -np.inf, -1e7, 2e6, 0.5, -1.0, 1.5, 3e7]
            dets[rng.integers(len(dets)), rng.integers(6)] = rng.choice(bad)
        if rng.random() < 0.02:
            dets = dets[:0]
            owners = owners[:0]
        looks = self.embeddings(owners) if self.dim else None
        order = rng.permutation(len(dets))
        dets = dets[order].astype(np.float32).reshape(-1, 6)
        if looks is None:
            return dets, timestamp, None
        return dets, timestamp, looks[order].astype(np.float32).reshape(-1, self.dim)


def strided_pair(
    dets: NDArray[np.float32], looks: NDArray[np.float32] | None, rng: np.random.Generator
) -> tuple[NDArray[np.float32], NDArray[np.float32] | None]:
    """The same values, sometimes in another memory layout: detections and embeddings alike."""
    choice = rng.random()

    def convert(array: NDArray[np.float32] | None) -> NDArray[np.float32] | None:
        if array is None:
            return None
        if choice < 0.05:
            return np.asfortranarray(array)
        if choice < 0.1:
            return np.repeat(array, 2, axis=0)[::2]
        if choice < 0.15:
            return array[:, ::-1].copy()[:, ::-1]
        return array

    return convert(dets), convert(looks)


def embedding_argument(
    looks: NDArray[np.float32] | None, rows: int, appearance: bool, rng: np.random.Generator
) -> NDArray[np.float32] | None:
    """What to pass as ``embeddings=``: the looks, or now and then something refused."""
    if not appearance:
        # Without appearance, embeddings are refused. Empty frames are refused too.
        return np.ones((rows, 2), dtype=np.float32) if rng.random() < 0.02 else None
    assert looks is not None
    choice = rng.random()
    if choice < 0.02:
        return None  # missing: refused unless the frame is empty
    if choice < 0.04 and len(looks):
        return looks[:-1].copy()  # one row short
    if choice < 0.05:
        return np.c_[looks, np.ones(len(looks), dtype=np.float32)]  # one number more per row
    if choice < 0.06 and len(looks):
        bad = looks.copy()
        bad[rng.integers(len(bad)), rng.integers(bad.shape[1])] = rng.choice([np.nan, np.inf])
        return bad
    return looks


INVALID_CAMERAS: tuple[Any, ...] = (
    np.eye(3),
    np.zeros((2, 2)),
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    [[1, 0, 0], [0, np.nan, 0]],
    [[1, 0, 0], [0, -1, 0]],  # mirrored
    [[0, 0, 0], [0, 0, 0]],  # flattened
    [[0.001, 0, 0], [0, 1, 0]],
    [[1, 0, 0], [0, 300, 0]],
    [[1, 0, 2e6], [0, 1, 0]],
    [[1, 0, 0], [0, 1, -np.inf]],
)


def about(point: FloatArray, linear: FloatArray) -> FloatArray:
    """``linear`` applied around ``point``, as a 3 by 3 matrix."""
    matrix = np.eye(3)
    matrix[:2, :2] = linear
    matrix[:2, 2] = point - linear @ point
    return matrix


def random_motion(rng: np.random.Generator, width: float) -> FloatArray:
    """A small camera move: a pan, a zoom, a turn and now and then a shear."""
    point = rng.uniform(0, width, 2)
    motion = np.eye(3)
    if rng.random() < 0.6:
        motion[:2, 2] = rng.normal(0, 8, 2)
    if rng.random() < 0.4:
        # A zoom that may differ along x and y, so that the stretches of the columns and the
        # rows of the matrix differ.
        scale = np.exp(rng.normal(0, 0.03, 2))
        motion = about(point, np.diag(scale)) @ motion
    if rng.random() < 0.4:
        angle = float(rng.normal(0, 0.02))
        turn = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        motion = about(point, np.array(turn)) @ motion
    if rng.random() < 0.1:
        motion = about(point, np.array([[1, rng.normal(0, 0.03)], [0, 1.0]])) @ motion
    return motion


class Camera:
    """The camera of one scene: how it moves between calls, and what the tracker is told.

    ``since_accepted`` is the motion from the frame of the last accepted call to this one,
    which is what the tracker is told. A refused call does not reset it.
    """

    def __init__(self, rng: np.random.Generator, enabled: bool) -> None:
        """Start at the identity. Without ``enabled`` no draw is ever made."""
        self.rng = rng
        self.enabled = enabled
        self.since_accepted: FloatArray = np.eye(3)

    def restart(self) -> None:
        """A reset forgets the previous call."""
        self.since_accepted = np.eye(3)

    def accepted(self) -> None:
        """The last call was taken, skipped or tracked."""
        self.since_accepted = np.eye(3)

    def step(self, video: Video) -> tuple[CameraArgument, str]:
        """Move the camera for the next call.

        Returns what to pass as ``camera=``, and what kind of call this is.
        """
        if not self.enabled:
            return None, "none"
        kind = str(self.rng.choice(CAMERA_CALLS, p=CAMERA_WEIGHTS))
        if kind == "none":  # the camera did not move, and nothing is passed
            return None, kind
        motion = random_motion(self.rng, video.width)
        video.move(motion)
        self.since_accepted = motion @ self.since_accepted
        if kind == "invalid":  # the world moved, but the matrix given is not allowed
            pick = INVALID_CAMERAS[int(self.rng.integers(len(INVALID_CAMERAS)))]
            return np.array(pick, dtype=np.float64), kind
        matrix = np.array(self.since_accepted[:2], dtype=np.float64)
        choice = self.rng.random()
        if choice < 0.1:  # the same values in another memory layout
            return np.asfortranarray(matrix), kind
        if choice < 0.2:
            return np.repeat(matrix, 2, axis=1)[:, ::2], kind
        return matrix, kind


def outcome(
    engine: "_core._Engine | ReferenceEngine",
    dets: NDArray[np.float32],
    timestamp: float,
    camera: CameraArgument = None,
    embeddings: NDArray[np.float32] | None = None,
) -> Output | str:
    """The output, or for a rejected frame what was wrong with it."""
    try:
        return engine.update(dets, timestamp, camera, embeddings)  # type: ignore[no-any-return]
    except ValueError as error:
        message = str(error)
        # The wording is free; which row or which check rejected the frame is not.
        row = re.match(r"dets\[\d+\] ", message)
        if row:
            return row.group()
        if message.startswith("camera"):
            return message.split(", got", 1)[0]
        if message.startswith("embeddings"):
            return message.split(", got", 1)[0]
        for kind in ("dets must have shape", "is not after the previous", "must be finite"):
            if kind in message:
                return kind
        raise AssertionError(f"unexpected message: {message}") from error


def box_tolerance(boxes: NDArray[np.float32], unseen_s: NDArray[np.float32]) -> NDArray[np.float32]:
    """Allowed difference in pixels for each edge of ``boxes [M, 4]``."""
    largest = np.abs(boxes).max(axis=1, keepdims=True)
    drift = BOX_DRIFT * np.minimum(unseen_s, 100.0)[:, None]
    return np.asarray(BOX_ATOL + BOX_RTOL * largest + drift)


def difference(got: Output, want: Output) -> str | None:
    """The first field in which two outputs differ, described, or None."""
    for name, a, b in zip(FIELDS, got, want, strict=True):
        if a.dtype != b.dtype or a.shape != b.shape:
            return f"{name}: {a.dtype}{a.shape} != {b.dtype}{b.shape}\n{a}\n{b}"
        if name in EXACT:
            same = np.array_equal(a, b)
        elif name == "boxes":
            unseen_s = want[FIELDS.index("unseen_s")]
            same = bool((np.abs(a - b) <= box_tolerance(b, unseen_s)).all())
        else:
            same = bool(np.allclose(a, b, rtol=1e-6, atol=TIME_ATOL))
        if not same:
            return f"{name}: engine\n{a}\nreference\n{b}"
    return None


def pairs_of(output: Output, ids: int) -> dict[int, int]:
    """``{track id: detection row}`` of the tracks older than id ``ids`` that matched."""
    return {
        int(track): int(det)
        for track, det in zip(output[0], output[4], strict=True)
        if det >= 0 and track < ids
    }


def float32_bound(engine: ReferenceEngine, track: Track) -> float:
    """How far a float32 engine's predicted box of ``track`` may be from the float64 one, in pixels.

    The engine keeps each centre and size in float32, so each is off by at most `EPS32` times its
    size, and each coordinate by `EPS32` times the largest coordinate ``M`` of the boxes that went
    into it. A track that moves by its average velocity takes that velocity from two centres over
    their time gap. The velocity error is then multiplied by the predicted time over the gap, and
    every prediction step rounds again. Over ``steps`` predictions since the last match the bound is
    ``EPS32 * M * (8 + 8 * predicted / gap + 4 * steps)``. The constants are generous. Stationary
    tracks have the first term only. A Kalman track has no bound derived here, so 0: none of its
    pairs is excused.
    """
    if engine.motion == CONSTANT_VELOCITY:
        return 0.0
    observations = track.observations
    average = engine.motion == AVERAGE_VELOCITY
    k = min(engine.velocity_steps, len(observations) - 1) if average else 0
    used = observations[: k + 1]
    largest = max([float(np.abs(track.box()).max())] + [float(np.abs(o.box).max()) for o in used])
    gap = observations[0].time - observations[k].time if k else 0.0
    ratio = (engine.time - observations[0].time) / gap if k else 0.0  # type: ignore[operator]
    steps = track.misses + 1
    return EPS32 * largest * (8 + 8 * ratio + 4 * steps)


def prove_tie(config: dict[str, Any], reference: LoggingReference, theirs: dict[int, int]) -> None:
    """Show that the engine's matching ``theirs`` is as good as the reference's.

    Go through the stages. While both chose the same pairs, their inputs to the
    next stage are the same. At the first stage where they differ, the engine's
    pairs must be one-to-one, each allowed, and their adjusted values must add up
    to the reference's best total. Which pairs are allowed is decided by the
    similarity, within `TIE_TOLERANCE`: a pair that close to the minimum may be
    taken or left. The adjusted values are at most the similarity, so at most 1, and
    the totals are compared within `TIE_TOLERANCE` as well. Raises AssertionError
    if not.

    One excuse is allowed: in a BBSI stage, a pair whose overlap float32 may see as none
    (`float32_bound`) may be missing from the engine. Then the engine's pairs must be the best
    of the other pairs, which the reference logs in `uncertain`.
    """
    assert len(set(theirs.values())) == len(theirs), f"a detection is used twice: {theirs}"
    remaining = dict(theirs)
    group_of = {
        int(class_id): index
        for index, group in enumerate(config.get("class_groups", []))
        for class_id in group
    }

    def class_key(class_id: int) -> tuple[int, int]:
        if class_id in group_of:
            return 1, group_of[class_id]
        return 0, class_id

    for number, (_, log) in enumerate(zip(config["stages"], reference.log, strict=False)):
        ids, dets, similarity, values, minimum, track_class, det_class = log[:7]
        uncertain = log.uncertain if log.uncertain is not None else np.zeros(similarity.shape, bool)
        same = np.ones(similarity.shape, dtype=bool)
        if config["same_class"]:
            for a, track in enumerate(track_class):
                for b, det in enumerate(det_class):
                    same[a, b] = class_key(track) == class_key(det)

        def best(above: float) -> dict[int, int]:
            pairs = best_matching(np.where(same & (similarity > above), values, 0.0))  # noqa: B023
            return {ids[a]: dets[b] for a, b in pairs}  # noqa: B023

        mine = best(minimum)
        chosen = {
            track: det
            for track, det in remaining.items()
            if track in ids
            and det in dets
            and same[ids.index(track), dets.index(det)]
            and similarity[ids.index(track), dets.index(det)] > minimum - TIE_TOLERANCE
        }
        if chosen == mine:
            for track in mine:
                del remaining[track]
            continue

        # A BBSI pair whose overlap float32 may see as none is not a candidate of the engine, so
        # its BBSI is 0 there. The engine is then right if it matches the best of the other pairs.
        excused = same & (similarity > minimum) & ~uncertain
        if uncertain.any() and chosen == {
            ids[a]: dets[b] for a, b in best_matching(np.where(excused, values, 0.0))
        }:
            return

        value = {
            (track, det): values[a, b] for a, track in enumerate(ids) for b, det in enumerate(dets)
        }
        # What any decision about the pairs near the minimum must still reach.
        needed = sum(value[p] for p in best(minimum + TIE_TOLERANCE).items())
        gap = needed - sum(value[p] for p in chosen.items())
        assert gap <= TIE_TOLERANCE, (
            f"not a tie: stage {number} totals differ by {gap:.3g}\n"
            f"engine {chosen}\nreference {mine}\ntracks {ids}\ndets {dets}\n"
            f"similarity\n{similarity}\nvalues\n{values}"
        )
        return
    raise AssertionError(f"the matchings differ but no stage does; engine pairs {theirs}")


def memory_difference(
    got: list[tuple[int, NDArray[np.float32] | None]], reference: ReferenceEngine
) -> str | None:
    """The first track whose appearance memory differs from the reference's, or None."""
    if [track for track, _ in got] != [track.id for track in reference.tracks]:
        return f"tracks {[track for track, _ in got]} != {[t.id for t in reference.tracks]}"
    for (track, vector), theirs in zip(got, reference.tracks, strict=True):
        if (vector is None) != (theirs.vector is None):
            return f"memory of track {track}: engine {vector}, reference {theirs.vector}"
        if vector is None or theirs.vector is None:
            continue  # both have none, or the check above refused it
        if not np.allclose(vector, theirs.vector, atol=MEMORY_TOLERANCE, rtol=0):
            return f"memory of track {track}: engine {vector}\nreference {theirs.vector}"
    return None


def run_scene(seed: int) -> tuple[int, bool, Counter[str]]:  # noqa: PLR0912, PLR0915 (one scene, read in order)
    """Compare one scene.

    Returns the frames compared, whether the scene ended in a tie, and what the scene did:
    the camera, the appearance rules that fired (from the reference) and the outcomes.
    Scenes without a moving camera or appearance draw nothing for them, so they are the same
    as before those existed.
    """
    rng = np.random.default_rng(seed)
    appearance = np.random.default_rng([seed, 3]).random() < APPEARANCE_SHARE
    video = Video(rng, int(rng.integers(1, 17)) if appearance else 0)
    config = random_config(rng, video.width, appearance)
    config |= fading(seed) | track_aware(seed) | class_settings(seed, config)
    everything = config | {"include": ALL_HIDDEN_STATES}
    engine = _core._Engine(**config)
    # A second engine that returns every track. ``include`` must only affect output.
    full = _core._Engine(**everything)
    reference = LoggingReference(**everything)
    # The same reference without fading, to see whether fading changes the output.
    plain = LoggingReference(**(everything | {"fade_s": 0.0})) if config["fade_s"] > 0 else None
    changed = False
    wanted = [1] + [number for bit, number in ((1, 0), (4, 2)) if config["include"] & bit]
    kind, noise = config["motion"]
    longest = NOISELESS_GAP if kind == 0 and noise[:2] == [0.0, 0.0] else LONG_GAP
    moving = np.random.default_rng([seed, 1]).random() < CAMERA_SHARE
    camera = Camera(np.random.default_rng([seed, 2]), moving)
    events: Counter[str] = Counter(
        scenes_with_camera=int(moving),
        scenes_with_appearance=int(appearance),
        scenes_with_fading=int(config["fade_s"] > 0),
        scenes_with_track_aware=int(config["new_track_max_iou"] < 1.0),
    )
    embedding_rng = np.random.default_rng([seed, 4])

    for frame in range(FRAMES):
        if rng.random() < 0.01:
            for subject in (engine, full, reference):
                subject.reset()
            if plain is not None:
                plain.reset()
            camera.restart()
            if appearance and rng.random() < 0.5:
                video.renew(int(rng.integers(1, 17)))  # the width may change after a reset
        argument, call = camera.step(video)
        if moving:
            events[f"camera calls: {call}"] += 1
        dets, timestamp, looks = video.frame()
        given, looks = strided_pair(dets, looks, rng)
        if rng.random() < 0.005:
            given = dets[:, :5]
        vectors = embedding_argument(looks, len(dets), appearance, embedding_rng)
        before = given.copy()
        embeddings_before = None if vectors is None else vectors.copy()
        held = None if argument is None else np.array(argument)
        next_id = reference.next_id
        previous = reference.time
        kept = reference.kept
        skipped = reference.skipped_frames
        reference.log = []
        if plain is not None:
            plain.log = []
        try:
            want = outcome(reference, given, timestamp, argument, vectors)
            if plain is not None and not changed:
                unfaded = outcome(plain, given, timestamp, argument, vectors)
                if isinstance(want, tuple) and isinstance(unfaded, tuple):
                    changed = difference(want, unfaded) is not None
                    events["scenes where fading changed the output"] += int(changed)
            got = outcome(full, given, timestamp, argument, vectors)
            shown = outcome(engine, given, timestamp, argument, vectors)
            assert np.array_equal(given, before, equal_nan=True), "the input was modified"
            if embeddings_before is not None:
                assert vectors is not None
                assert np.array_equal(vectors, embeddings_before, equal_nan=True), (
                    "the embeddings were modified"
                )
            if held is not None:
                assert np.array_equal(argument, held, equal_nan=True), "the camera matrix changed"
            if vectors is not None:
                events["frames with embeddings"] += 1

            if isinstance(want, str) or isinstance(got, str) or isinstance(shown, str):
                assert isinstance(want, str), f"only the engine rejects: {got}"
                assert got == want, f"rejections differ: {got!r} != {want!r}"
                assert shown == want, f"rejections differ: {shown!r} != {want!r}"
                if want.startswith("camera"):
                    events["refused for the camera"] += 1
                if want.startswith("embeddings"):
                    events["refused for the embeddings"] += 1
            else:
                assert isinstance(got, tuple)
                wrong = difference(got, want)
                if wrong is not None:
                    theirs = pairs_of(got, next_id)
                    assert theirs != pairs_of(want, next_id), wrong
                    prove_tie(config, reference, theirs)
                    events.update(reference.fired)
                    events.update(video.counts)
                    return frame, True, events
                # The configured engine returns exactly the wanted rows of the full one.
                keep = np.isin(got[5], wanted)
                for name, a, b in zip(FIELDS, shown, got, strict=True):
                    assert np.array_equal(a, b[keep]), f"include changes {name}"
                if reference.skipped_frames > skipped:
                    events["skipped frames"] += 1
                else:
                    events["tracked frames"] += 1
                    if kept is not None:
                        events["tracked with a kept matrix"] += 1
                camera.accepted()
            assert full.stats() == reference.stats(), "stats differ"
            assert engine.stats() == reference.stats(), "stats differ"
            if appearance:
                for subject in (engine, full):
                    wrong = memory_difference(subject._memory(), reference)  # type: ignore[attr-defined]
                    assert wrong is None, wrong
        except Exception as error:
            raise AssertionError(
                f"scene {seed}, frame {frame}: {error}\n"
                f"config {config}\ntime {timestamp!r}\ndets {dets.tolist()}\n"
                f"embeddings {None if vectors is None else vectors.tolist()}\n"
                f"camera {held!r}\n"
                f"Replay: TRACKY_PROPERTY_SCENE={seed} pytest {__file__}"
            ) from error
        if previous is not None and (reference.time or previous) - previous > longest:
            events.update(reference.fired)
            events.update(video.counts)
            return frame + 1, False, events
    events.update(reference.fired)
    events.update(video.counts)
    return FRAMES, False, events


def test_engine_matches_reference() -> None:
    if SCENE is not None:
        run_scene(int(SCENE))
        return
    start = time.monotonic()
    scenes = frames = ties = 0
    events: Counter[str] = Counter()
    while scenes == 0 or time.monotonic() - start < SECONDS:
        compared, tied, scene_events = run_scene(SEED * 10_000_000 + scenes)
        scenes += 1
        frames += compared
        ties += tied
        events.update(scene_events)
    print(f"seed {SEED}: {scenes} scenes, {frames} frames compared, {ties} ended in a tie")
    print(f"seed {SEED}: camera: {dict(sorted(events.items()))}")
    assert ties <= max(MIN_TIES_ALLOWED, MAX_TIE_SHARE * scenes), (
        f"{ties} of {scenes} scenes ended in a tie, far more than rounding explains"
    )


def proof_log(
    similarity: list[list[float]],
    values: list[list[float]] | None = None,
    minimum: float = 0.1,
    uncertain: list[list[bool]] | None = None,
) -> LoggingReference:
    """A reference that logged one stage: tracks 1, 2, ... and detections 0, 1, ..."""
    reference = LoggingReference.__new__(LoggingReference)
    table = np.array(similarity)
    ids = list(range(1, table.shape[0] + 1))
    dets = list(range(table.shape[1]))
    adjusted = table if values is None else np.array(values)
    classes = [0] * len(ids), [0] * len(dets)
    unsure = None if uncertain is None else np.array(uncertain, dtype=bool)
    reference.log = [StageLog(ids, dets, table, adjusted, minimum, *classes, unsure)]
    return reference


def proof_config(per_radian: float = 0.0) -> dict[str, Any]:
    prefer = [(DIRECTION, per_radian, 3.0, 0.0)] if per_radian else []
    return {"stages": [(1, 7, [(0, 0.0)], 0.1, 0.0, prefer)], "same_class": True}


def check_proof(
    config: dict[str, Any], reference: LoggingReference, theirs: dict[int, int], is_tie: bool
) -> None:
    if is_tie:
        prove_tie(config, reference, theirs)
    else:
        with pytest.raises(AssertionError):
            prove_tie(config, reference, theirs)


@pytest.mark.parametrize(
    ("stage_pairs", "is_tie"),
    [({1: 0}, True), ({2: 0}, False), ({3: 0}, False), ({1: 0, 2: 0}, False), ({}, False)],
)
def test_tie_proof(stage_pairs: dict[int, int], is_tie: bool) -> None:
    """The proof itself. Tracks 1 and 2 tie for detection 0 and track 3 is clearly worse.

    The reference takes track 2, so only track 1 is a tie that differs.
    """
    reference = proof_log([[0.5], [0.5 + 1e-8], [0.4]])
    check_proof(proof_config(), reference, stage_pairs, is_tie)


@pytest.mark.parametrize(("margin", "is_tie"), [(1e-6, True), (1e-3, False)])
def test_tie_proof_at_the_minimum(margin: float, is_tie: bool) -> None:
    """The engine may leave a pair that is only just above ``min_similarity``."""
    reference = proof_log([[0.5 + margin]], minimum=0.5)
    check_proof(proof_config(), reference, {}, is_tie)


@pytest.mark.parametrize(("lead", "is_tie"), [(5e-6, True), (1e-3, False)])
def test_tie_proof_uses_the_adjusted_values(lead: float, is_tie: bool) -> None:
    """The similarity favours track 1 but the adjusted values favour track 2.

    The tolerance of the totals is `TIE_TOLERANCE`, 1e-5, as the values are at most 1.
    """
    reference = proof_log([[0.9], [0.5]], values=[[0.5], [0.5 + lead]])
    check_proof(proof_config(per_radian=1.0), reference, {1: 0}, is_tie)


def test_tie_proof_allows_by_similarity_not_by_value() -> None:
    # Track 1's pair is not allowed, however large its adjusted value.
    reference = proof_log([[0.05], [0.5]], values=[[0.9], [0.4]])
    check_proof(proof_config(per_radian=1.0), reference, {1: 0}, False)


def test_uncertain_bbsi_pair_at_a_tiny_overlap() -> None:
    """A pair overlapping by about a hundredth of a pixel is uncertain in float32.

    The reference's stationary track is exact, while the engine reconstructs its box in
    float32; at a large coordinate a tiny overlap can be seen as none, so the pair is logged
    as uncertain. A clear overlap is not uncertain.
    """
    reference = LoggingReference(
        strong=0.6,
        weak=0.6,
        new_track=0.6,
        strong_per_tenfold=0.0,
        new_track_per_tenfold=0.0,
        motion=(2, []),
        replay_gaps=False,
        stages=[(1, 7, [(3, 0.0)], 1 / 3, 0.0, [])],
        confirm_hits=1,
        max_unseen_s=1.0,
        max_tracks=10,
        same_class=True,
        include=0,
        drop_invalid=False,
        skip_bad_time=False,
        edge_margin=0.0,
        edge_unseen_s=1.0,
    )
    reference.log = []
    first = np.array([[100_000.0, 0.0, 100_100.0, 100.0, 0.9, 0.0]], dtype=np.float32)
    reference.update(first, 0.0)
    # One float32 step below 100100 is about 0.008 px, an overlap of about a hundredth of a pixel.
    near = np.array(
        [[100_099.992_187_5, 0.0, 100_199.992_187_5, 100.0, 0.9, 0.0]], dtype=np.float32
    )
    clear = np.array([[100_050.0, 0.0, 100_150.0, 100.0, 0.9, 0.0]], dtype=np.float32)
    assert reference.uncertain_pairs([0], near.astype(np.float64), [0])[0, 0]
    assert not reference.uncertain_pairs([0], clear.astype(np.float64), [0])[0, 0]


@pytest.mark.parametrize(
    ("uncertain", "theirs", "is_tie"),
    [
        # Track 1's pair may be missing from the engine: the engine's choice is the best without it.
        ([[True], [False]], {2: 0}, True),
        # Nothing is uncertain: track 1 is the reference's choice and the engine misses it.
        ([[False], [False]], {2: 0}, False),
        # Track 2's pair is certain, so the engine must take it.
        ([[True], [False]], {}, False),
    ],
)
def test_tie_proof_excuses_only_uncertain_pairs(
    uncertain: list[list[bool]], theirs: dict[int, int], is_tie: bool
) -> None:
    reference = proof_log([[0.6], [0.5]], uncertain=uncertain)
    check_proof(proof_config(), reference, theirs, is_tie)


# Planted mistakes: each must be caught by the scenes above. See `ruff` and mypy notes.
MAX_SCENES = 300  # a mistake is usually caught in the first few dozen


def memory_by_score(base: type[ReferenceEngine], strong_of: Callable[[Any], float]) -> type:
    """The memory update, with the strong level chosen by ``strong_of``."""

    class Mistake(base):  # type: ignore[valid-type,misc]
        def remember(self, track: Track, vector: NDArray[np.float64], score: float) -> None:
            if track.vector is None:
                track.vector = vector.copy()
                return
            keep, by_score = self.appearance
            share = keep
            if by_score:
                strong = strong_of(self)
                share = keep + (1 - keep) * (1 - (score - strong) / (1 - strong))
            mixed = share * track.vector + (1 - share) * vector
            length = float(np.linalg.norm(mixed))
            if length < 1e-5:
                return
            track.vector = mixed / length

    return Mistake


def not_normalized(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def remember(self, track: Track, vector: NDArray[np.float64], score: float) -> None:
            if track.vector is None:
                track.vector = vector.copy()
                return
            keep, _ = self.appearance
            track.vector = keep * track.vector + (1 - keep) * vector  # no division

    return Mistake


def keep_swapped(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401 (the reference's keywords)
            super().__init__(**kwargs)
            if self.appearance is not None:
                keep, by_score = self.appearance
                self.appearance = (1 - keep, by_score)

    return Mistake


def weak_changes_memory(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def correct(self, track: Track, row: NDArray[np.float64], index: int, time: float) -> None:
            super().correct(track, row, index, time)
            if row[4] <= self.limits.strong and self.vectors[index] is not None:
                self.remember(track, self.vectors[index], float(row[4]))

    return Mistake


def second_over_candidates(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def stand_out(
            self, cos: NDArray[np.float64], values: NDArray[np.float64], boost: float
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            # Only the overlapping pairs count for the gaps.
            return super().stand_out(np.where(values > 0, cos, np.nan), values, boost)

    return Mistake


def boost_not_capped(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def bonus(
            self,
            tracks: list[int],
            dets: list[int],
            values: NDArray[np.float64],
            weight: float,
            boost: float,
        ) -> NDArray[np.float64]:
            return super().bonus(tracks, dets, values, weight, 1e9)  # no cap

    return Mistake


def floor_without_min_iou(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def adjusted(
            self,
            tracks: list[int],
            rows: NDArray[np.float64],
            dets: list[int],
            similarity: NDArray[np.float64],
            prefer: list[tuple[int, float, float, float]],
            *,
            before: NDArray[np.float64] | None = None,
        ) -> NDArray[np.float64]:
            relaxed = [
                (kind, a, -1.0 if kind == APPEARANCE_FLOOR else b, c) for kind, a, b, c in prefer
            ]
            return super().adjusted(tracks, rows, dets, similarity, relaxed, before=before)

    return Mistake


def height_overlap_ignored(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def product(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            terms: list[tuple[int, float]],
        ) -> FloatArray:
            return super().product(
                tracks, rows, dets, [(kind, b) for kind, b in terms if kind != HEIGHT_OVERLAP]
            )

    return Mistake


def confidence_wrong_sign(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def adjusted(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            similarity: FloatArray,
            prefer: list[tuple[int, float, float, float]],
            *,
            before: FloatArray | None = None,
        ) -> FloatArray:
            flipped = [(kind, -a if kind == CONFIDENCE else a, b, c) for kind, a, b, c in prefer]
            return super().adjusted(tracks, rows, dets, similarity, flipped, before=before)

    return Mistake


def confidence_ignored(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def adjusted(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            similarity: FloatArray,
            prefer: list[tuple[int, float, float, float]],
            *,
            before: FloatArray | None = None,
        ) -> FloatArray:
            gone = [(kind, 0.0 if kind == CONFIDENCE else a, b, c) for kind, a, b, c in prefer]
            return super().adjusted(tracks, rows, dets, similarity, gone, before=before)

    return Mistake


def shape_ignored(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def adjusted(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            similarity: FloatArray,
            prefer: list[tuple[int, float, float, float]],
            *,
            before: FloatArray | None = None,
        ) -> FloatArray:
            gone = [(kind, 0.0 if kind == SHAPE else a, b, c) for kind, a, b, c in prefer]
            return super().adjusted(tracks, rows, dets, similarity, gone, before=before)

    return Mistake


def shape_uses_squared_error(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def shape(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            values: FloatArray,
            weight: float,
        ) -> FloatArray:
            predicted = np.array([self.tracks[t].box() for t in tracks]).reshape(-1, 4)
            last_seen = np.array([self.tracks[t].observations[0].box for t in tracks]).reshape(
                -1, 4
            )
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
                    cue[a, b] = weight * math.exp(-(dw * dw + dh * dh))
            return self.lower_to_best(values, cue)

    return Mistake


def mahalanobis_ignored(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def adjusted(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            similarity: FloatArray,
            prefer: list[tuple[int, float, float, float]],
            *,
            before: FloatArray | None = None,
        ) -> FloatArray:
            gone = [(kind, 0.0 if kind == MAHALANOBIS else a, b, c) for kind, a, b, c in prefer]
            return super().adjusted(tracks, rows, dets, similarity, gone, before=before)

    return Mistake


def mahalanobis_without_filter_variance(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def mahalanobis(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            values: FloatArray,
            weight: float,
        ) -> FloatArray:
            predicted = np.array([self.tracks[t].box() for t in tracks]).reshape(-1, 4)
            detections = rows[dets, :4]
            cue = np.zeros_like(values)
            for a, t in enumerate(tracks):
                track = self.tracks[t]
                t_box = centre_size(predicted[a])
                variance = self.r * size_squared(track.x)
                for b in range(len(dets)):
                    d_box = centre_size(detections[b])
                    d2 = 0.0
                    for k in range(4):
                        if variance[k] > 0.0:
                            diff = t_box[k] - d_box[k]
                            d2 += diff * diff / variance[k]
                    cue[a, b] = weight * math.exp(-d2 / 9.4877)
            return self.lower_to_best(values, cue)

    return Mistake


def zero_rows_are_vectors(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def embedding_vectors(
            self, embeddings: NDArray[np.float32] | None, valid: list[bool]
        ) -> list[NDArray[np.float64] | None]:
            vectors = super().embedding_vectors(embeddings, valid)
            if embeddings is None or self.appearance is None or not valid:
                return vectors
            matrix = np.asarray(embeddings, dtype=np.float32).astype(np.float64)
            for i, vector in enumerate(vectors):
                if vector is None and valid[i] and not matrix[i].any():
                    vectors[i] = np.zeros(matrix.shape[1])  # a zero row taken as a vector
            return vectors

    return Mistake


def fade_on_confirmed(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def fade_factors(self, tracks: list[int]) -> FloatArray:
            # Every track fades, not only the lost ones.
            assert self.fade is not None
            assert self.time is not None
            fade_s, fade_to = self.fade
            return np.array(
                [
                    float(
                        np.float32(
                            max(math.exp(-(self.time - self.tracks[t].last_seen) / fade_s), fade_to)
                        )
                    )
                    for t in tracks
                ]
            )

    return Mistake


def fade_without_this_frame(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def move(self, dt: float) -> None:
            self.before_frame = self.time
            super().move(dt)

        def fade_factors(self, tracks: list[int]) -> FloatArray:
            # The time since the last match is measured to the previous frame, one step short.
            factors = np.ones(len(tracks))
            if self.fade is None:
                return factors
            fade_s, fade_to = self.fade
            for a, t in enumerate(tracks):
                if self.tracks[t].state == LOST:
                    unseen_s = self.before_frame - self.tracks[t].last_seen
                    factors[a] = float(np.float32(max(math.exp(-unseen_s / fade_s), fade_to)))
            return factors

    return Mistake


def floor_reads_faded(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def adjusted(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            similarity: FloatArray,
            prefer: list[tuple[int, float, float, float]],
            *,
            before: FloatArray,
        ) -> FloatArray:
            # The floor's test reads the faded similarity, as the minimum does.
            return super().adjusted(tracks, rows, dets, similarity, prefer, before=similarity)

    return Mistake


def fade_to_ignored(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401 (the reference's keywords)
            super().__init__(**kwargs)
            # A lost track fades to 0, not to fade_to.
            if self.fade is not None:
                self.fade = (self.fade[0], 0.0)

    return Mistake


def fade_after_minimum(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def similarity(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            terms: list[tuple[int, float]],
        ) -> tuple[FloatArray, FloatArray]:
            # The minimum and the class check see the unfaded similarity.
            unfaded = self.product(tracks, rows, dets, terms)
            return unfaded, unfaded

        def adjusted(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            similarity: FloatArray,
            prefer: list[tuple[int, float, float, float]],
            *,
            before: FloatArray,
        ) -> FloatArray:
            faded = similarity * self.fade_factors(tracks)[:, None]
            values = super().adjusted(tracks, rows, dets, faded, prefer, before=before)
            # The log holds what this mistake decided from: the unfaded similarity.
            self.log[-1] = self.log[-1]._replace(similarity=similarity)
            return values

    return Mistake


def fade_after_prefer(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def similarity(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            terms: list[tuple[int, float]],
        ) -> tuple[FloatArray, FloatArray]:
            unfaded = self.product(tracks, rows, dets, terms)
            return unfaded, unfaded

        def adjusted(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            similarity: FloatArray,
            prefer: list[tuple[int, float, float, float]],
            *,
            before: FloatArray,
        ) -> FloatArray:
            values = super().adjusted(tracks, rows, dets, similarity, prefer, before=before)
            values = values * self.fade_factors(tracks)[:, None]  # after the direction and the rest
            # The log holds what this mistake added up: the faded values.
            self.log[-1] = self.log[-1]._replace(values=values.copy())
            return values

    return Mistake


def fade_on_appearance(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def similarity(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            terms: list[tuple[int, float]],
        ) -> tuple[FloatArray, FloatArray]:
            # Fades appearance stages too, which should not fade at all.
            before = self.product(tracks, rows, dets, terms).astype(np.float32).astype(np.float64)
            if self.fade is None:
                return before, before
            faded = before * self.fade_factors(tracks)[:, None]
            return before, faded.astype(np.float32).astype(np.float64)

    return Mistake


def new_track_suppression_ignored(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401 (the reference's keywords)
            super().__init__(**kwargs)
            self.new_track_max_iou = 1.0

    return Mistake


def per_class_ignored(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401 (the reference's keywords)
            super().__init__(**kwargs)
            self.per_class = {}
            self.track_aware = self.new_track_max_iou < 1.0

    return Mistake


def per_class_lifecycle_ignored(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def confirm_hits_for(self, class_id: int) -> int:
            return self.confirm_hits

        def max_unseen_for(self, class_id: int) -> float:
            return self.max_unseen_s

        def edge_unseen_for(self, class_id: int) -> float:
            return self.edge_unseen_s

        def new_track_max_iou_for(self, class_id: int) -> float:
            return self.new_track_max_iou

    return Mistake


def class_groups_ignored(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def classes_match(self, first: int, second: int) -> bool:
            return first == second

    return Mistake


def missing_vectors_match(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def product(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            terms: list[tuple[int, float]],
        ) -> FloatArray:
            # A missing vector counts as a perfect appearance match.
            predicted = np.array([self.tracks[t].box() for t in tracks]).reshape(-1, 4)
            last_seen = np.array([self.tracks[t].observations[0].box for t in tracks]).reshape(
                -1, 4
            )
            detections = rows[dets, :4]
            result = np.ones((len(tracks), len(dets)))
            for kind, buffer in terms:
                if kind == IOU:
                    result *= iou_matrix(predicted, detections, buffer)
                elif kind == IOU_LAST_SEEN:
                    result *= iou_matrix(last_seen, detections, buffer)
                elif kind == BBSI:
                    result *= bbsi_matrix(predicted, detections)
                elif kind == APPEARANCE:
                    cos = np.ones((len(tracks), len(dets)))
                    for a, t in enumerate(tracks):
                        vector = self.tracks[t].vector
                        for b, i in enumerate(dets):
                            other = self.vectors[i]
                            if vector is not None and other is not None:
                                cos[a, b] = min(1.0, max(0.0, float(vector @ other)))
                    result *= cos
                else:
                    assert kind == SCORE
                    result *= rows[dets, 4]
            return result

    return Mistake


def appearance_threshold_inclusive(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def match(self, rows: FloatArray, level: dict[int, int]) -> dict[int, int]:
            # Includes pairs equal to the minimum of an appearance stage.
            matches: dict[int, int] = {}
            for number, (dets_bits, state_bits, terms, _, _, prefer) in enumerate(self.stages):
                tracks = [
                    t
                    for t, track in enumerate(self.tracks)
                    if t not in matches and track.state & state_bits
                ]
                used = set(matches.values())
                dets = [i for i in sorted(level) if i not in used and level[i] & dets_bits]
                before, similarity = self.similarity(tracks, rows, dets, terms)
                if any(kind == APPEARANCE for kind, _ in terms):
                    allowed = similarity >= self.limits.min_similarity[number]
                else:
                    allowed = similarity > self.limits.min_similarity[number]
                if self.same_class:
                    for a, t in enumerate(tracks):
                        for b, i in enumerate(dets):
                            allowed[a, b] &= self.tracks[t].class_id == int(rows[i, 5])
                self.current_allowed = allowed
                values = self.adjusted(tracks, rows, dets, similarity, prefer, before=before)
                for a, b in best_matching(np.where(allowed, values, 0.0)):
                    matches[tracks[a]] = dets[b]
            return matches

    return Mistake


def appearance_absolute_cosine(base: type[ReferenceEngine]) -> type:
    class Mistake(base):  # type: ignore[valid-type,misc]
        def product(
            self,
            tracks: list[int],
            rows: FloatArray,
            dets: list[int],
            terms: list[tuple[int, float]],
        ) -> FloatArray:
            # Takes the absolute cosine, so opposite looks match too.
            predicted = np.array([self.tracks[t].box() for t in tracks]).reshape(-1, 4)
            last_seen = np.array([self.tracks[t].observations[0].box for t in tracks]).reshape(
                -1, 4
            )
            detections = rows[dets, :4]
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
                            cos[a, b] = min(1.0, abs(float(vector @ other)))
                    result *= cos
                else:
                    assert kind == SCORE
                    result *= rows[dets, 4]
            return result

    return Mistake


MISTAKES: dict[str, Callable[[type[ReferenceEngine]], type]] = {
    "memory not normalized": not_normalized,
    "keep and 1 - keep swapped": keep_swapped,
    "weak detections change the memory": weak_changes_memory,
    "by_score uses the configured strong level": lambda base: memory_by_score(
        base, lambda engine: float(np.float32(engine.strong))
    ),
    "second highest over candidate pairs": second_over_candidates,
    "boost not capped": boost_not_capped,
    "floor applied without min_iou": floor_without_min_iou,
    "zero rows treated as vectors": zero_rows_are_vectors,
    "fade applied to confirmed tracks too": fade_on_confirmed,
    "fade measured to the previous frame": fade_without_this_frame,
    "floor reads the similarity after fading": floor_reads_faded,
    "fade applied after the minimum": fade_after_minimum,
    "fade applied after prefer": fade_after_prefer,
    "fade_to ignored": fade_to_ignored,
    "appearance stage fades": fade_on_appearance,
    "missing appearance vectors match": missing_vectors_match,
    "appearance minimum is inclusive": appearance_threshold_inclusive,
    "appearance cosine uses absolute value": appearance_absolute_cosine,
    "height overlap ignored": height_overlap_ignored,
    "confidence cue has the wrong sign": confidence_wrong_sign,
    "confidence cue ignored": confidence_ignored,
    "shape cue ignored": shape_ignored,
    "shape cue uses squared error": shape_uses_squared_error,
    "mahalanobis cue ignored": mahalanobis_ignored,
    "mahalanobis ignores filter variance": mahalanobis_without_filter_variance,
    "new track suppression ignored": new_track_suppression_ignored,
    "per-class overrides ignored": per_class_ignored,
    "per-class lifecycle ignored": per_class_lifecycle_ignored,
    "class groups ignored": class_groups_ignored,
}


def run_faded_floor_scene() -> None:
    """Two lost tracks that want one detection, with fading and the appearance floor.

    Track 1 looks like the detection and overlaps it by 0.6, above the floor's 0.5, but by
    only 0.3 once faded. Track 2 overlaps it more and looks different. The floor must read
    the similarity before fading, and then track 1 wins. Random scenes rarely show this.
    """
    config = presets.tracky(appearance=True, confirm_hits=1, fade_s=0.01, fade_to=0.5)
    args = _engine_arguments(config, ("lost",), "raise", "raise", image_size=None, meta=b"")
    args.pop("meta")
    engine, reference = _core._Engine(**args), LoggingReference(**args)

    def at(*lefts: float) -> NDArray[np.float32]:
        rows = [[x, 0.0, x + 100.0, 100.0, 0.9, 0.0] for x in lefts]
        return np.array(rows, dtype=np.float32).reshape(-1, 6)

    looks = np.eye(2, dtype=np.float32)
    frames = [(at(-25.0, 17.0), looks)] * 3 + [(at(), looks[:0])] * 2 + [(at(0.0), looks[:1])]
    for frame, (dets, embeddings) in enumerate(frames):
        reference.log = []
        want = outcome(reference, dets, frame / 30, None, embeddings)
        got = outcome(engine, dets, frame / 30, None, embeddings)
        assert isinstance(want, tuple)
        assert isinstance(got, tuple)
        found = difference(want, got)
        assert found is None, f"frame {frame}: {found}"
    assert got[0][got[4] == 0].tolist() == [1]


def run_mahalanobis_scene() -> None:
    """One detection between a small track and a larger, less certain one.

    It overlaps the small track more, but is nearer to the large one in the filter's metric.
    """
    config = presets.boosttrack(
        confirm_hits=1, buffer=0, min_iou=0.2, shape_weight=0, mahalanobis_weight=10.0
    )
    args = _engine_arguments(config, (), "raise", "raise", image_size=None, meta=b"")
    args.pop("meta")
    engine, reference = _core._Engine(**args), LoggingReference(**args)
    sizes = ([(10.0, 10.0), (12.0, 12.0)], [(11.8, 10.0)])
    for frame, boxes in enumerate(sizes):
        dets = np.array([[0.0, 0.0, w, h, 0.9, 0.0] for w, h in boxes], dtype=np.float32)
        reference.log = []
        want = outcome(reference, dets, frame / 10, None, None)
        got = outcome(engine, dets, frame / 10, None, None)
        assert isinstance(want, tuple)
        assert isinstance(got, tuple)
        found = difference(want, got)
        assert found is None, f"frame {frame}: {found}"
    assert got[0].tolist() == [2]


# Scenes made by hand for rules that random scenes rarely show.
HAND_MADE = {"faded floor": run_faded_floor_scene, "mahalanobis": run_mahalanobis_scene}


@pytest.mark.parametrize("name", list(HAND_MADE))
def test_hand_made_scenes_match(name: str) -> None:
    HAND_MADE[name]()


@pytest.mark.parametrize("name", list(MISTAKES))
def test_the_property_test_catches_the_mistake(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenes are run with the mistaken reference in place of ``LoggingReference``."""
    mistake = MISTAKES[name](LoggingReference)
    monkeypatch.setattr(sys.modules[__name__], "LoggingReference", mistake)
    # Scene 485 catches an appearance stage being faded. The scenes made by hand catch
    # the floor's similarity being read after fading, and the Mahalanobis cue being ignored.
    for scene in (*range(MAX_SCENES), 485, *HAND_MADE):
        try:
            if isinstance(scene, int):
                run_scene(scene)
            else:
                HAND_MADE[scene]()
        except AssertionError as error:
            print(f"{name}: caught at scene {scene}: {str(error).splitlines()[0][:120]}")
            return
    pytest.fail(f"{name}: not caught in {MAX_SCENES} scenes")
