"""The Rust engine gives the same tracks as ``ReferenceEngine`` on random input.

Each scene is a random config and a short random video, fully determined by its
seed. Ids, ``det_index``, states, classes, scores, counters and the frames that
are rejected must be equal. Ages and unseen times must agree within `TIME_ATOL`
and boxes within `box_tolerance`.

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

Environment variables:

- ``TRACKY_PROPERTY_SECONDS``: how long to run, default 10.
- ``TRACKY_PROPERTY_SEED``: which set of scenes to run, default 0.
- ``TRACKY_PROPERTY_SCENE``: run only this scene, to replay a failure.
"""

import os
import re
import time
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from reference.assignment import best_matching
from reference.tracker import ReferenceEngine
from tracky import _core

SECONDS = float(os.environ.get("TRACKY_PROPERTY_SECONDS", "10"))
SEED = int(os.environ.get("TRACKY_PROPERTY_SEED", "0"))
SCENE = os.environ.get("TRACKY_PROPERTY_SCENE")

FRAMES = 40
ALL_HIDDEN_STATES = 5  # tentative and lost, so that every track is returned
TIME_ATOL = 1e-6  # seconds; both sides round the same float64 difference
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


class LoggingReference(ReferenceEngine):
    """Keeps the similarities of every stage of the latest frame."""

    log: list[tuple[list[int], list[int], NDArray[np.float64], list[int], list[int]]]

    def similarity(
        self,
        tracks: list[int],
        rows: NDArray[np.float64],
        dets: list[int],
        terms: list[tuple[int, float]],
    ) -> NDArray[np.float64]:
        """The reference's similarity, logged."""
        result = super().similarity(tracks, rows, dets, terms)
        self.log.append(
            (
                [self.tracks[t].id for t in tracks],
                list(dets),
                result.copy(),
                [self.tracks[t].class_id for t in tracks],
                [int(rows[i, 5]) for i in dets],
            )
        )
        return result


def random_config(rng: np.random.Generator) -> dict[str, Any]:
    """Keyword arguments of an engine that accepts them."""
    strong = rng.uniform(0.3, 0.8)
    weak = rng.choice([strong, rng.uniform(0, strong)])
    stages = []
    for _ in range(rng.integers(1, 4)):
        terms = [(0, float(rng.choice([0, 0, 0.1, 0.5, 2.0])))]
        terms += [(1, 0.0)] * int(rng.integers(0, 3))
        rng.shuffle(terms)
        stages.append(
            (
                int(rng.integers(1, 4)),
                int(rng.integers(1, 8)),
                [(int(kind), float(value)) for kind, value in terms],
                float(rng.choice([0, 0.1, 0.2, 0.5, 0.9])),
            )
        )
    motion = np.array([0.35, 0.75, 0.05, 0.05, 1.0])  # the defaults
    if rng.random() < 0.5:
        motion *= np.exp(rng.uniform(-2, 1.5, 5))
    if rng.random() < 0.05:  # a filter without process noise
        motion[: rng.integers(1, 3)] = 0
    return {
        "strong": float(strong),
        "weak": float(weak),
        "new_track": float(rng.choice([strong, min(1.0, strong + 0.1), 1.0 - 0.3 * rng.random()])),
        "motion": tuple(motion.tolist()),
        "stages": stages,
        "confirm_hits": int(rng.integers(1, 5)),
        "max_unseen_s": float(rng.choice([0, 1 / 30, 0.1, 0.5, 1, 100])),
        # Kept small: the reference's matching in pure Python is cubic in this.
        "max_tracks": int(rng.choice([1, 3, 8, 40])),
        "same_class": bool(rng.integers(2)),
        "include": int(rng.choice([0, 1, 4, 5])),
        "drop_invalid": bool(rng.integers(2)),
        "skip_bad_time": bool(rng.integers(2)),
    }


class Video:
    """Random objects that move at constant speed, seen through a poor detector."""

    def __init__(self, rng: np.random.Generator) -> None:
        """Place the objects."""
        self.rng = rng
        n = int(rng.integers(1, 16))
        self.width = float(rng.choice([200, 600, 1500]))
        self.position = rng.uniform(0, self.width, (n, 2))
        self.velocity = rng.normal(0, 60, (n, 2))
        self.size = rng.uniform(15, 120, (n, 2))
        self.class_id = rng.integers(0, 3, n)
        self.time = float(rng.choice([0.0, 1.7e9, -50.0]))
        self.huge_steps = rng.random() < 0.1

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

        seen = rng.random(len(self.size)) < 0.85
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


def outcome(
    engine: "_core._Engine | ReferenceEngine", dets: NDArray[np.float32], timestamp: float
) -> Output | str:
    """The output, or for a rejected frame what was wrong with it."""
    try:
        return engine.update(dets, timestamp)  # type: ignore[no-any-return]
    except ValueError as error:
        message = str(error)
        # The wording is free; which row or which check rejected the frame is not.
        row = re.match(r"dets\[\d+\] ", message)
        if row:
            return row.group()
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
    pairs must be one-to-one, each allowed, and add up to the reference's best
    total, all within `TIE_TOLERANCE`. A pair that close to ``min_similarity``
    may be taken or left. Raises AssertionError if not.
    """
    assert len(set(theirs.values())) == len(theirs), f"a detection is used twice: {theirs}"
    remaining = dict(theirs)
    for number, (stage, log) in enumerate(zip(config["stages"], reference.log, strict=False)):
        ids, dets, similarity, track_class, det_class = log
        minimum = float(np.float32(stage[3]))
        same = np.ones(similarity.shape, dtype=bool)
        if config["same_class"]:
            same = np.equal.outer(track_class, det_class).reshape(similarity.shape)

        def best(above: float) -> dict[int, int]:
            pairs = best_matching(np.where(same & (similarity > above), similarity, 0.0))  # noqa: B023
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
            (track, det): similarity[a, b]
            for a, track in enumerate(ids)
            for b, det in enumerate(dets)
        }
        # What any decision about the pairs near the minimum must still reach.
        needed = sum(value[p] for p in best(minimum + TIE_TOLERANCE).items())
        gap = needed - sum(value[p] for p in chosen.items())
        assert gap <= TIE_TOLERANCE, (
            f"not a tie: stage {number} totals differ by {gap:.3g}\n"
            f"engine {chosen}\nreference {mine}\ntracks {ids}\ndets {dets}\n{similarity}"
        )
        return
    raise AssertionError(f"the matchings differ but no stage does; engine pairs {theirs}")


def run_scene(seed: int) -> tuple[int, bool]:
    """Compare one scene. Returns the frames compared and whether it ended in a tie."""
    rng = np.random.default_rng(seed)
    config = random_config(rng)
    everything = config | {"include": ALL_HIDDEN_STATES}
    engine = _core._Engine(**config)
    # A second engine that returns every track. ``include`` must only affect output.
    full = _core._Engine(**everything)
    reference = LoggingReference(**everything)
    wanted = [1] + [number for bit, number in ((1, 0), (4, 2)) if config["include"] & bit]
    video = Video(rng)
    longest = NOISELESS_GAP if config["motion"][:2] == (0.0, 0.0) else LONG_GAP

    for frame in range(FRAMES):
        if rng.random() < 0.01:
            for subject in (engine, full, reference):
                subject.reset()
        dets, timestamp = video.frame()
        given = strided(dets, rng)
        if rng.random() < 0.005:
            given = dets[:, :5]
        before = given.copy()
        next_id = reference.next_id
        previous = reference.time
        reference.log = []
        try:
            want = outcome(reference, given, timestamp)
            got = outcome(full, given, timestamp)
            shown = outcome(engine, given, timestamp)
            assert np.array_equal(given, before, equal_nan=True), "the input was modified"

            if isinstance(want, str) or isinstance(got, str) or isinstance(shown, str):
                assert isinstance(want, str), f"only the engine rejects: {got}"
                assert got == want, f"rejections differ: {got!r} != {want!r}"
                assert shown == want, f"rejections differ: {shown!r} != {want!r}"
            else:
                assert isinstance(got, tuple)
                wrong = difference(got, want)
                if wrong is not None:
                    theirs = pairs_of(got, next_id)
                    assert theirs != pairs_of(want, next_id), wrong
                    prove_tie(config, reference, theirs)
                    return frame, True
                # The configured engine returns exactly the wanted rows of the full one.
                keep = np.isin(got[5], wanted)
                for name, a, b in zip(FIELDS, shown, got, strict=True):
                    assert np.array_equal(a, b[keep]), f"include changes {name}"
            assert full.stats() == reference.stats(), "stats differ"
            assert engine.stats() == reference.stats(), "stats differ"
        except Exception as error:
            raise AssertionError(
                f"scene {seed}, frame {frame}: {error}\n"
                f"config {config}\ntime {timestamp!r}\ndets {dets.tolist()}\n"
                f"Replay: TRACKY_PROPERTY_SCENE={seed} pytest {__file__}"
            ) from error
        if previous is not None and (reference.time or previous) - previous > longest:
            return frame + 1, False
    return FRAMES, False


def test_engine_matches_reference() -> None:
    if SCENE is not None:
        run_scene(int(SCENE))
        return
    start = time.monotonic()
    scenes = frames = ties = 0
    while scenes == 0 or time.monotonic() - start < SECONDS:
        compared, tied = run_scene(SEED * 10_000_000 + scenes)
        scenes += 1
        frames += compared
        ties += tied
    print(f"seed {SEED}: {scenes} scenes, {frames} frames compared, {ties} ended in a tie")
    assert ties <= max(MIN_TIES_ALLOWED, MAX_TIE_SHARE * scenes), (
        f"{ties} of {scenes} scenes ended in a tie, far more than rounding explains"
    )


@pytest.mark.parametrize(
    ("stage_pairs", "is_tie"),
    [({1: 0}, True), ({2: 0}, False), ({3: 0}, False), ({1: 0, 2: 0}, False), ({}, False)],
)
def test_tie_proof(stage_pairs: dict[int, int], is_tie: bool) -> None:
    """The proof itself. Tracks 1 and 2 tie for detection 0 and track 3 is clearly worse.

    The reference takes track 2, so only track 1 is a tie that differs.
    """
    config = {"stages": [(1, 7, [(0, 0.0)], 0.1)], "same_class": True}
    reference = LoggingReference.__new__(LoggingReference)
    similarity = np.array([[0.5], [0.5 + 1e-8], [0.4]])
    reference.log = [([1, 2, 3], [0], similarity, [0, 0, 0], [0])]
    if is_tie:
        prove_tie(config, reference, stage_pairs)
    else:
        with pytest.raises(AssertionError):
            prove_tie(config, reference, stage_pairs)


@pytest.mark.parametrize(("margin", "is_tie"), [(1e-6, True), (1e-3, False)])
def test_tie_proof_at_the_minimum(margin: float, is_tie: bool) -> None:
    """The engine may leave a pair that is only just above ``min_similarity``."""
    config = {"stages": [(1, 7, [(0, 0.0)], 0.5)], "same_class": True}
    reference = LoggingReference.__new__(LoggingReference)
    reference.log = [([1], [0], np.array([[0.5 + margin]]), [0], [0])]
    if is_tie:
        prove_tie(config, reference, {})
    else:
        with pytest.raises(AssertionError):
            prove_tie(config, reference, {})
