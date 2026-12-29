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

About a third of the scenes have a moving camera. Each call then moves the objects of the
video with a random pan, zoom, turn or sometimes shear, and passes the matrix from the
previous accepted call to this one, as ``camera=``. Some calls pass ``None`` (and the
camera stays), some pass a matrix that is not allowed. Skipped frames keep their matrices,
and a refused call does not count, so the matrix of the next call also covers the motion of
the refused one. Other scenes pass ``None`` on every call.

Environment variables:

- ``TRACKY_PROPERTY_SECONDS``: how long to run, default 10.
- ``TRACKY_PROPERTY_SEED``: which set of scenes to run, default 0.
- ``TRACKY_PROPERTY_SCENE``: run only this scene, to replay a failure.
"""

import os
import re
import time
from collections import Counter
from typing import Any, NamedTuple

import numpy as np
import pytest
from numpy.typing import NDArray

from reference.assignment import best_matching
from reference.tracker import ReferenceEngine, Stage
from tracky import _core

FloatArray = NDArray[np.float64]
CameraArgument = NDArray[np.float64] | None

SECONDS = float(os.environ.get("TRACKY_PROPERTY_SECONDS", "10"))
SEED = int(os.environ.get("TRACKY_PROPERTY_SEED", "0"))
SCENE = os.environ.get("TRACKY_PROPERTY_SCENE")

FRAMES = 40
CAMERA_SHARE = 1 / 3  # of scenes with a moving camera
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


class LoggingReference(ReferenceEngine):
    """Keeps the values of every stage of the latest frame."""

    log: list[StageLog]

    def adjusted(
        self,
        tracks: list[int],
        rows: NDArray[np.float64],
        dets: list[int],
        similarity: NDArray[np.float64],
        prefer: list[tuple[float, int, float]],
    ) -> NDArray[np.float64]:
        """The reference's adjusted values, logged."""
        values = super().adjusted(tracks, rows, dets, similarity, prefer)
        self.log.append(
            StageLog(
                [self.tracks[t].id for t in tracks],
                list(dets),
                similarity.copy(),
                values.copy(),
                self.limits.min_similarity[len(self.log)],
                [self.tracks[t].class_id for t in tracks],
                [int(rows[i, 5]) for i in dets],
            )
        )
        return values


def random_stage(rng: np.random.Generator, new: bool) -> Stage:
    """One matching stage, with the new blocks only if ``new``."""
    kind = int(rng.choice([0, 2, 3])) if new else 0
    buffer = 0.0 if kind == 3 else float(rng.choice([0, 0, 0.1, 0.5, 2.0]))
    terms = [(kind, buffer)] + [(1, 0.0)] * int(rng.integers(0, 3))
    rng.shuffle(terms)
    minimum = float(rng.choice([0, 0.1, 0.2, 0.5, 0.9]))
    if kind == 3:
        minimum = float(rng.choice([1 / 3, 0.4, 0.5, 0.7, 0.9]))
    step = 0.0
    prefer = []
    if new and rng.random() < 0.4:
        step = float(rng.choice([-1.0, -0.2, -0.05, 0.05, 0.2, 1.0]))
    if new and rng.random() < 0.7:
        per_radian = float(rng.choice([0.0, 0.2, 0.2, 1.0, 10.0]))
        min_shift = float(rng.choice([0, 0.05, 0.1, 0.25, 1]))
        prefer = [(per_radian, int(rng.choice([1, 2, 3, 3, 5, 30])), min_shift)]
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


def random_config(rng: np.random.Generator, width: float) -> dict[str, Any]:
    """Keyword arguments of an engine that accepts them, for a ``width`` square image."""
    new = rng.random() < 0.5
    strong = rng.uniform(0.3, 0.8)
    weak = rng.choice([strong, rng.uniform(0, strong)])
    stages = [random_stage(rng, new) for _ in range(rng.integers(1, 4))]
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
    new_track = rng.choice([strong, min(1.0, strong + 0.1), 1.0 - 0.3 * rng.random()])
    if not (strong_step or new_track_step):
        new_track = max(new_track, strong)  # it may only be below with a step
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
    }


class Video:
    """Random objects that move at constant speed, seen through a poor detector.

    An object is not seen while its centre is outside the image, ``width`` pixels
    square, and now and then for several frames in a row. Outside, it may turn back.
    """

    def __init__(self, rng: np.random.Generator) -> None:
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

    def move(self, motion: FloatArray) -> None:
        """Move the objects as a camera move shows them.

        Positions move by the whole matrix, velocities and sizes by its linear part, and
        sizes by the stretch of each column.
        """
        linear, shift = motion[:2, :2], motion[:2, 2]
        self.position = self.position @ linear.T + shift
        self.velocity = self.velocity @ linear.T
        self.size = self.size * np.linalg.norm(linear, axis=0)

    def frame(self) -> tuple[NDArray[np.float32], float]:
        """Detections ``[N, 6]`` and the time of the next frame, which may be bad."""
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
        if rng.random() < 0.08 and len(dets):  # usually makes a row invalid
            bad = [np.nan, np.inf, -np.inf, -1e7, 2e6, 0.5, -1.0, 1.5, 3e7]
            dets[rng.integers(len(dets)), rng.integers(6)] = rng.choice(bad)
        if rng.random() < 0.02:
            dets = dets[:0]
        return rng.permutation(dets).astype(np.float32).reshape(-1, 6), timestamp


def strided(dets: NDArray[np.float32], rng: np.random.Generator) -> NDArray[np.float32]:
    """The same values, sometimes in another memory layout."""
    choice = rng.random()
    if choice < 0.05:
        return np.asfortranarray(dets)
    if choice < 0.1:
        return np.repeat(dets, 2, axis=0)[::2]
    if choice < 0.15:
        return dets[:, ::-1].copy()[:, ::-1]
    return dets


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
) -> Output | str:
    """The output, or for a rejected frame what was wrong with it."""
    try:
        return engine.update(dets, timestamp, camera)  # type: ignore[no-any-return]
    except ValueError as error:
        message = str(error)
        # The wording is free; which row or which check rejected the frame is not.
        row = re.match(r"dets\[\d+\] ", message)
        if row:
            return row.group()
        if message.startswith("camera"):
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
    """
    assert len(set(theirs.values())) == len(theirs), f"a detection is used twice: {theirs}"
    remaining = dict(theirs)
    for number, (_, log) in enumerate(zip(config["stages"], reference.log, strict=False)):
        ids, dets, similarity, values, minimum, track_class, det_class = log
        same = np.ones(similarity.shape, dtype=bool)
        if config["same_class"]:
            same = np.equal.outer(track_class, det_class).reshape(similarity.shape)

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


def run_scene(seed: int) -> tuple[int, bool, Counter[str]]:  # noqa: PLR0912, PLR0915 (one scene, read in order)
    """Compare one scene.

    Returns the frames compared, whether the scene ended in a tie, and what the camera
    did in it. Scenes without a moving camera draw nothing for it, so they are the same
    as before the camera existed.
    """
    rng = np.random.default_rng(seed)
    video = Video(rng)
    config = random_config(rng, video.width)
    everything = config | {"include": ALL_HIDDEN_STATES}
    engine = _core._Engine(**config)
    # A second engine that returns every track. ``include`` must only affect output.
    full = _core._Engine(**everything)
    reference = LoggingReference(**everything)
    wanted = [1] + [number for bit, number in ((1, 0), (4, 2)) if config["include"] & bit]
    kind, noise = config["motion"]
    longest = NOISELESS_GAP if kind == 0 and noise[:2] == [0.0, 0.0] else LONG_GAP
    moving = np.random.default_rng([seed, 1]).random() < CAMERA_SHARE
    camera = Camera(np.random.default_rng([seed, 2]), moving)
    events: Counter[str] = Counter(scenes_with_camera=int(moving))

    for frame in range(FRAMES):
        if rng.random() < 0.01:
            for subject in (engine, full, reference):
                subject.reset()
            camera.restart()
        argument, call = camera.step(video)
        if moving:
            events[f"camera calls: {call}"] += 1
        dets, timestamp = video.frame()
        given = strided(dets, rng)
        if rng.random() < 0.005:
            given = dets[:, :5]
        before = given.copy()
        held = None if argument is None else np.array(argument)
        next_id = reference.next_id
        previous = reference.time
        kept = reference.kept
        skipped = reference.skipped_frames
        reference.log = []
        try:
            want = outcome(reference, given, timestamp, argument)
            got = outcome(full, given, timestamp, argument)
            shown = outcome(engine, given, timestamp, argument)
            assert np.array_equal(given, before, equal_nan=True), "the input was modified"
            if held is not None:
                assert np.array_equal(argument, held, equal_nan=True), "the camera matrix changed"

            if isinstance(want, str) or isinstance(got, str) or isinstance(shown, str):
                assert isinstance(want, str), f"only the engine rejects: {got}"
                assert got == want, f"rejections differ: {got!r} != {want!r}"
                assert shown == want, f"rejections differ: {shown!r} != {want!r}"
                if want.startswith("camera"):
                    events["refused for the camera"] += 1
            else:
                assert isinstance(got, tuple)
                wrong = difference(got, want)
                if wrong is not None:
                    theirs = pairs_of(got, next_id)
                    assert theirs != pairs_of(want, next_id), wrong
                    prove_tie(config, reference, theirs)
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
        except Exception as error:
            raise AssertionError(
                f"scene {seed}, frame {frame}: {error}\n"
                f"config {config}\ntime {timestamp!r}\ndets {dets.tolist()}\n"
                f"camera {held!r}\n"
                f"Replay: TRACKY_PROPERTY_SCENE={seed} pytest {__file__}"
            ) from error
        if previous is not None and (reference.time or previous) - previous > longest:
            return frame + 1, False, events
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
    similarity: list[list[float]], values: list[list[float]] | None = None, minimum: float = 0.1
) -> LoggingReference:
    """A reference that logged one stage: tracks 1, 2, ... and detections 0, 1, ..."""
    reference = LoggingReference.__new__(LoggingReference)
    table = np.array(similarity)
    ids = list(range(1, table.shape[0] + 1))
    dets = list(range(table.shape[1]))
    adjusted = table if values is None else np.array(values)
    classes = [0] * len(ids), [0] * len(dets)
    reference.log = [StageLog(ids, dets, table, adjusted, minimum, *classes)]
    return reference


def proof_config(per_radian: float = 0.0) -> dict[str, Any]:
    prefer = [(per_radian, 3, 0.0)] if per_radian else []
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
