"""Hostile input through the public `Tracker`.

Every call must return valid output or raise ValueError (which includes
ConfigError) or TypeError. A Rust panic arrives as a BaseException and fails the
test, and a hang ends the process with a traceback after `HANG_SECONDS`.

The random tests are reproducible. ``TRACKY_FUZZ_EXAMPLES`` sets how many
streams to try (default 150); hypothesis shrinks a failure to a small one and
prints it.
"""

# Deliberately wrong types are passed to the typed API.
# ruff: noqa: ANN401

import faulthandler
import math
import os
import sys
import threading
from collections.abc import Callable, Iterator
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

import tracky
from tracky import Config, ConfigError, Tracker, Tracks

EXAMPLES = int(os.environ.get("TRACKY_FUZZ_EXAMPLES", "150"))
HANG_SECONDS = 120.0
ALLOWED = (ValueError, TypeError)
FIELDS = ("ids", "boxes", "scores", "class_ids", "det_index", "states", "age_s", "unseen_s")
DTYPES = (np.int64, np.float32, np.float32, np.int32, np.int32, np.uint8, np.float32, np.float32)
NAN, INF = float("nan"), float("inf")


@pytest.fixture(autouse=True)
def no_hang() -> Iterator[None]:
    """A hang inside native code cannot be interrupted, so end the process."""
    faulthandler.dump_traceback_later(HANG_SECONDS, exit=True, file=sys.__stderr__)
    yield
    faulthandler.cancel_dump_traceback_later()


def fuzz(examples: int) -> Callable[[Any], Any]:
    """Hypothesis settings of the random tests: seeded, with no time limit per example."""
    return settings(
        max_examples=examples,
        deadline=None,
        derandomize=True,
        database=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


def check(tracks: Tracks, rows: int, include: tuple[str, ...]) -> None:
    """The invariants of every output."""
    count = len(tracks)
    for name, dtype in zip(FIELDS, DTYPES, strict=True):
        array = getattr(tracks, name)
        assert array.dtype == dtype, name
        assert array.shape == ((count, 4) if name == "boxes" else (count,)), name
        assert array.flags.owndata, f"{name} does not own its data"
    boxes = tracks.boxes
    assert np.isfinite(boxes).all(), boxes
    assert (boxes[:, 2:] > boxes[:, :2]).all(), boxes
    assert (tracks.ids >= 1).all(), tracks.ids
    assert (np.diff(tracks.ids) > 0).all(), tracks.ids
    matched = tracks.det_index[tracks.det_index != -1]
    assert ((matched >= 0) & (matched < rows)).all(), tracks.det_index
    assert len(set(matched.tolist())) == len(matched), tracks.det_index
    states = {1} | {0 for s in include if s == "tentative"} | {2 for s in include if s == "lost"}
    assert set(tracks.states.tolist()) <= states, tracks.states
    assert ((tracks.det_index == -1) == (tracks.states == 2)).all(), tracks.det_index
    assert ((tracks.scores >= 0) & (tracks.scores <= 1)).all(), tracks.scores
    assert (tracks.unseen_s >= 0).all(), tracks.unseen_s
    assert (tracks.age_s >= tracks.unseen_s).all(), tracks.age_s


def snapshot(tracks: Tracks) -> list[bytes]:
    """Every output array as bytes."""
    return [getattr(tracks, name).tobytes() for name in FIELDS]


# Configs from the public classes.

unit = st.floats(0, 1)


def noise(low: float) -> st.SearchStrategy[float]:
    """A motion noise value, from ``low`` to the largest allowed."""
    return st.sampled_from([low, 1e-3, 0.05, 1.0, 100.0, 1e6]) | st.floats(low, 1e6)


steps_per_tenfold = st.sampled_from([0.0, 0.0, 0.1, -0.1, 1.0, -1.0])


def motions() -> st.SearchStrategy[Any]:
    """Any motion model."""
    return st.one_of(
        st.builds(
            tracky.ConstantVelocity,
            position_noise=noise(0.0),
            velocity_noise=noise(0.0),
            detection_noise=noise(1e-6),
            start_position_noise=noise(1e-6),
            start_velocity_noise=noise(0.0),
            replay_gaps=st.booleans(),
        ),
        st.builds(tracky.AverageVelocity, steps=st.sampled_from([1, 2, 5, 30])),
        st.just(tracky.Stationary()),
    )


@st.composite
def stages(draw: st.DrawFn) -> tracky.Match:
    """Any valid Match."""
    box: tracky.config.Similarity = draw(
        st.builds(
            tracky.IoU,
            buffer=st.sampled_from([0.0, 0.1, 1.0, 100.0]),
            track_box=st.sampled_from(["predicted", "last_seen"]),
        )
        | st.just(tracky.BBSI())
    )
    low = 1 / 3 if isinstance(box, tracky.BBSI) else 0.0
    prefer = st.builds(
        tracky.Direction,
        per_radian=st.sampled_from([0.0, 0.2, 10.0]),
        steps=st.sampled_from([1, 3, 30]),
        min_shift=st.sampled_from([0.0, 0.3, 100.0]),
    )
    states = st.lists(
        st.sampled_from(["tentative", "confirmed", "lost"]), min_size=1, max_size=3, unique=True
    )
    return tracky.Match(
        dets=draw(st.sampled_from(["strong", "weak", "any"])),
        tracks=draw(states),
        similarity=math.prod(draw(st.lists(st.just(tracky.Score()), max_size=2)), start=box),
        min_similarity=draw(
            st.sampled_from([low, 0.5, 1 - 2**-53]) | st.floats(low, 1, exclude_max=True)
        ),
        min_similarity_per_tenfold=draw(steps_per_tenfold),
        prefer=draw(st.lists(prefer, max_size=1)),
    )


@st.composite
def configs(draw: st.DrawFn) -> Config:
    """Any valid Config."""
    strong = draw(unit)
    weak = draw(st.just(strong) | st.floats(0, strong))
    strong_step, new_track_step = draw(steps_per_tenfold), draw(steps_per_tenfold)
    lowest = 0.0 if strong_step or new_track_step else strong
    new_track = draw(st.none() | st.floats(lowest, 1))
    try:
        return Config(
            scores=tracky.ScoreLevels(
                strong=strong,
                weak=weak,
                new_track=new_track,
                strong_per_tenfold=strong_step,
                new_track_per_tenfold=new_track_step,
            ),
            stages=draw(st.lists(stages(), min_size=1, max_size=4)),
            motion=draw(motions()),
            lifecycle=tracky.Lifecycle(
                confirm_hits=draw(st.sampled_from([1, 2, 3, 1_000_000])),
                max_unseen_s=draw(st.sampled_from([0.0, 1e-9, 0.1, 1.0, 1e9, 1e308])),
                max_tracks=draw(st.sampled_from([1, 2, 5, 1000])),
                edge_margin=draw(st.sampled_from([0.0, 0.0, 0.1, 0.49])),
                edge_unseen_s=draw(st.sampled_from([0.0, 0.1, 1.0, 1e308])),
            ),
            same_class=draw(st.booleans()),
        )
    except ConfigError:
        assume(False)
        raise


# Frames.

ANCHORS = [  # x1, y1, width, height: matches happen because boxes repeat
    (0.0, 0.0, 10.0, 20.0),
    (5.0, 0.0, 10.0, 20.0),
    (-500.0, -300.0, 100.0, 50.0),
    (999_000.0, -1e6, 1000.0, 1000.0),
    (-1e6, -1e6, 2e6, 2e6),
    (3.0, 4.0, 1e-3, 1e-3),
    (500_000.0, 0.0, 0.03125, 10.0),
    (0.0, 0.0, 1e-30, 1e-30),
]
SPECIAL = [NAN, INF, -INF, -0.0, 0.0, 1e-45, -1.0, 1.0, 0.5, 1e6, -1e6, 1e7, 3.4e38, 2.0**24]

anything = st.sampled_from(SPECIAL) | st.floats(width=32)


@st.composite
def plausible_rows(draw: st.DrawFn) -> list[float]:
    """A detection near one of the anchors."""
    x, y, w, h = draw(st.sampled_from(ANCHORS))
    dx, dy = draw(st.sampled_from([0.0, 0.0, 0.1, -0.3])), draw(st.sampled_from([0.0, 0.2]))
    score = draw(st.sampled_from([0.0, 0.3, 0.9, 1.0]) | unit)
    class_id = draw(st.sampled_from([0, 0, 0, 1, -5, 2**24]))
    return [x + dx * w, y + dy * h, x + dx * w + w, y + dy * h + h, score, class_id]


def spoil(row: list[float], column: int, value: float) -> list[float]:
    """``row`` with one value replaced."""
    return [*row[:column], value, *row[column + 1 :]]


rows = st.one_of(
    plausible_rows(),
    st.builds(spoil, plausible_rows(), st.integers(0, 5), anything),
    st.lists(anything, min_size=6, max_size=6),
)
frames = st.one_of(
    st.lists(plausible_rows(), max_size=8),
    st.lists(rows, max_size=5),
    st.builds(lambda row, n: [row] * n, plausible_rows(), st.sampled_from([2, 50, 500])),
    st.just([]),
)
steps = st.one_of(
    st.sampled_from([1 / 30] * 8 + [0.0, -1.0, 1e-9, 5e-324, 100.0, 1e12, 1e300, NAN, INF]),
    st.floats(),
)


def as_dets(frame: list[list[float]]) -> NDArray[np.float32]:
    """Rows as ``[N, 6]`` float32."""
    with np.errstate(over="ignore"):
        return np.array(frame, dtype=np.float32).reshape(-1, 6)


@fuzz(EXAMPLES)
@given(
    config=configs(),
    video=st.lists(st.tuples(frames, steps), min_size=1, max_size=12),
    fps=st.sampled_from([None, None, None, 30.0, 1e-300, 1e300, 5e-324]),
    start=st.sampled_from([0.0, 0.0, 1.7e9, -1e9, -1e308, 1e15]),
    invalid=st.sampled_from(["raise", "drop"]),
    on_bad_time=st.sampled_from(["raise", "skip"]),
    include=st.sampled_from([(), ("tentative",), ("lost",), ("tentative", "lost")]),
    image_size=st.sampled_from([(1920, 1080), (1e-9, 1e-9), (1e308, 1e308)]),
)
def test_streams(  # noqa: PLR0917 (hypothesis passes them by name)
    config: Config,
    video: list[tuple[list[list[float]], float]],
    fps: float | None,
    start: float,
    invalid: Any,
    on_bad_time: Any,
    include: tuple[Any, ...],
    image_size: tuple[float, float],
) -> None:
    """Valid output or a clean error, and a refused frame leaves no trace.

    ``twin`` only ever sees the frames that ``tracker`` accepted.
    """
    options: dict[str, Any] = {
        "fps": fps,
        "invalid": invalid,
        "on_bad_time": on_bad_time,
        "include": include,
        "image_size": image_size,
    }
    tracker, twin = Tracker(config, **options), Tracker(config, **options)
    time = accepted = start
    kept: list[tuple[Tracks, list[bytes]]] = []
    for frame, step in video:
        time += step
        dets = as_dets(frame)
        before = dets.tobytes()
        timestamp = None if fps is not None else time
        skipped = tracker.stats.skipped_frames
        stats = tracker.stats
        try:
            tracks = tracker.update(dets, timestamp)
        except ALLOWED:
            assert tracker.stats == stats, "a refused frame changed the counters"
            # Only a bad time is taken back. After a frame refused for its boxes
            # the clock stays, so a tracker that had moved to it would differ.
            if not (math.isfinite(time) and time > accepted):
                time = accepted
            continue
        finally:
            assert dets.tobytes() == before, "the input was modified"
        check(tracks, len(dets), include)
        kept.append((tracks, snapshot(tracks)))
        if tracker.stats.skipped_frames != skipped:
            assert len(tracks) == 0
            continue
        assert snapshot(twin.update(dets, timestamp)) == snapshot(tracks)
        accepted = time
    assert tracker.stats._replace(skipped_frames=0) == twin.stats
    for tracks, taken in kept:
        assert snapshot(tracks) == taken, "a later frame changed an earlier result"


REFUSED: dict[str, tuple[Any, float]] = {
    "invalid row": ([[0, 0, 10, 10, 0.9, 0], [0, 0, NAN, 10, 0.9, 0]], 0.35),
    "wrong shape": ([[0, 0, 10, 10, 0.9]], 0.35),
    "infinite time": ([[0, 0, 10, 10, 0.9, 0]], INF),
    "old time": ([[0, 0, 10, 10, 0.9, 0]], 0.0),
}


@pytest.mark.parametrize("kind", REFUSED)
def test_tracking_goes_on_as_if_a_refused_frame_was_never_sent(kind: str) -> None:
    """A moving object, so that a changed clock or track would show in its box."""
    tracker, twin = Tracker("bytetrack"), Tracker("bytetrack")
    for step in range(8):
        dets = as_dets([[4 * step, 0, 4 * step + 20, 20, 0.9, 0]])
        time = 0.1 * step
        if step == 3:
            bad, bad_time = REFUSED[kind]
            with pytest.raises(ValueError, match=r"."):
                tracker.update(bad, bad_time)
        assert snapshot(tracker.update(dets, time + 0.1)) == snapshot(twin.update(dets, time + 0.1))
    assert tracker.stats == twin.stats


@pytest.mark.parametrize("value", [NAN, INF, -INF])
@pytest.mark.parametrize("column", range(6))
def test_no_value_may_be_nan_or_infinite(column: int, value: float) -> None:
    """Each column, with the row refused or dropped."""
    good = [0, 0, 10, 10, 0.9, 0]
    dets = as_dets([good, spoil(good, column, value)])
    tracker = Tracker("bytetrack", fps=30)
    with pytest.raises(ValueError, match=r"dets\[1\]"):
        tracker.update(dets)
    dropping = Tracker("bytetrack", fps=30, invalid="drop", confirm_hits=1)
    assert dropping.update(dets).det_index.tolist() == [0]
    assert dropping.stats.invalid_boxes == 1


def test_writing_into_results_does_not_reach_the_tracker() -> None:
    """Results are copies."""
    tracker, twin = (Tracker("bytetrack", fps=30, include=("lost",)) for _ in range(2))
    dets = as_dets([[0, 0, 10, 10, 0.9, 1], [50, 50, 70, 70, 0.8, 2]])
    for frame in (dets, dets[:1], dets):
        tracks = tracker.update(frame)
        assert snapshot(tracks) == snapshot(twin.update(frame))
        for name in FIELDS:
            getattr(tracks, name)[...] = 1


@pytest.mark.parametrize("name", list(tracky.presets.PRESETS))
def test_crowds(name: str) -> None:
    """Thousands of boxes, all different, all identical, or one repeated."""
    rng = np.random.default_rng(0)
    tracker = Tracker(name, fps=30, include=("tentative", "lost"), image_size=(2000, 2000))
    appearing = tracky.config.uses_appearance(tracker.config)
    spread = rng.uniform(-1000, 1000, (1500, 2))
    dense = rng.uniform(0, 100, (1200, 2))
    for corner in (spread, spread + 1, dense, np.zeros((500, 2)), np.zeros((1500, 2))):
        dets = np.c_[corner, corner + 40, rng.random(len(corner)), np.zeros(len(corner))]
        # Random looks: the crowd has no identities to agree on, only load to carry.
        looks = rng.normal(size=(len(corner), 4)).astype(np.float32) if appearing else None
        for frame, rows in (
            (dets, looks),
            (dets, looks),
            (dets[::-1], None if looks is None else looks[::-1]),
            (dets[:0], None if looks is None else looks[:0]),
        ):
            tracks = tracker.update(frame.astype(np.float32), embeddings=rows)
            check(tracks, len(frame), ("tentative", "lost"))
            assert len(tracks) <= 1000
    # In a crowd sfsort raises new_track_score to nearly 1, and presets with
    # new_track_max_iou suppress overlapping new boxes, so fewer tracks start.
    assert tracker.stats.tracks_started > 0
    if name != "sfsort" and tracker.config.lifecycle.new_track_max_iou == 1.0:
        assert tracker.stats.tracks_started > 1000


def test_the_largest_capacity() -> None:
    """The largest ``max_tracks`` allocates and tracks."""
    config = tracky.presets.bytetrack()
    config = Config(
        stages=config.stages,
        scores=config.scores,
        lifecycle=tracky.Lifecycle(max_tracks=1_000_000, confirm_hits=1_000_000),
    )
    tracker = Tracker(config, fps=30)
    for _ in range(3):
        check(tracker.update(as_dets([[0, 0, 10, 10, 0.9, 0]] * 500)), 500, ())


@pytest.mark.parametrize(
    "timestamps",
    [
        [0.0, 1e-300, 2e-300],
        [-1e308, 0.0, 1e308],
        [0.0, 1e39, 1e40],
        [1e15, 1e15 + 0.125, 1e15 + 0.25],
        [0.0, 1e300, 1.7e308],
    ],
)
def test_extreme_times(timestamps: list[float]) -> None:
    """Gaps from below float64 rounding to beyond float32."""
    tracker = Tracker("bytetrack", include=("lost",), max_unseen_s=1e308)
    dets = as_dets([[0, 0, 10, 10, 0.9, 0], [900_000, 0, 999_000, 1e6, 0.9, 0]])
    for timestamp, frame in zip(timestamps, (dets, dets[1:], dets), strict=True):
        tracks = tracker.update(frame, timestamp)
        assert np.isfinite(tracks.boxes).all()
        assert not np.isnan(tracks.age_s).any()


# Array types and layouts.

PLAIN = np.array([[0, 0, 10, 20, 1, 3], [30, 40, 70, 90, 1, 0]], dtype=np.float32)


def unaligned(array: NDArray[np.float32]) -> NDArray[np.float32]:
    """A copy at an address that float32 is not aligned to."""
    raw = np.zeros(array.nbytes + 1, dtype=np.uint8)
    view = raw[1:].view(np.float32).reshape(array.shape)
    view[...] = array
    return view


def read_only(array: NDArray[np.float32]) -> NDArray[np.float32]:
    """A copy that cannot be written."""
    copy = array.copy()
    copy.flags.writeable = False
    return copy


LAYOUTS: dict[str, Callable[[NDArray[np.float32]], Any]] = {
    **{
        code: (lambda a, code=code: a.astype(code))
        for code in ("f2", ">f4", "f8", ">f8", "g", "u1", "i2", "i4", "i8", ">i4", "u8")
    },
    "list": lambda a: a.tolist(),
    "fortran": np.asfortranarray,
    "every other row": lambda a: np.repeat(a, 2, axis=0)[::2],
    "every other column": lambda a: np.repeat(a, 2, axis=1)[:, ::2],
    "reversed rows": lambda a: a[::-1].copy()[::-1],
    "reversed columns": lambda a: a[:, ::-1].copy()[:, ::-1],
    "transposed": lambda a: a.T.copy().T,
    "read-only": read_only,
    "unaligned": unaligned,
    "subclass": lambda a: a.view(np.recarray),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layouts_give_the_same_tracks(layout: str) -> None:
    """Dtype, byte order and strides do not matter."""
    given = LAYOUTS[layout](PLAIN)
    before = np.asarray(given).tobytes()
    tracker, plain = Tracker("bytetrack", fps=30), Tracker("bytetrack", fps=30)
    for _ in range(2):
        tracks = tracker.update(given)
        assert snapshot(tracks) == snapshot(plain.update(PLAIN))
        check(tracks, 2, ())
    assert np.asarray(given).tobytes() == before


def test_one_row_broadcast_many_times() -> None:
    """A read-only view with stride 0."""
    dets = np.broadcast_to(PLAIN[0], (500, 6))
    check(Tracker("bytetrack", fps=30).update(dets), 500, ())


WRONG: list[Any] = [
    np.float32(1),
    np.zeros(6, np.float32),
    np.zeros((1, 5), np.float32),
    np.zeros((1, 7), np.float32),
    np.zeros((6, 1), np.float32),
    np.zeros((1, 1, 6), np.float32),
    np.zeros((0, 0), np.float32),
    np.zeros((2, 0), np.float32),
    np.zeros((1, 6), object),
    np.zeros((1, 6), bool),
    np.zeros((1, 6), complex),
    np.zeros((1, 6), "U3"),
    np.zeros((1, 6), "datetime64[s]"),
    np.zeros(1, [("x", "f4")]),
    None,
    5,
    "boxes",
    b"123456",
    {},
    set(),
    [[0, 0, 1, 1, 0.9, 0], [0]],
    [[0, 0, 10**400, 1, 0.9, 0]],
    [[None] * 6],
    (row for row in PLAIN),
    object(),
]


@pytest.mark.parametrize("dets", WRONG, ids=range(len(WRONG)))
def test_wrong_input_is_refused(dets: Any) -> None:
    """Wrong shapes and types."""
    tracker = Tracker("bytetrack", fps=30)
    with pytest.raises(ALLOWED):
        tracker.update(dets)
    assert tracker.stats.frames == 0


@fuzz(EXAMPLES)
@given(
    boxes=st.sampled_from([None, [], [[0, 0, 1, 1]], PLAIN[:, :4], PLAIN, "x", [[0, 0, NAN, 1]]]),
    scores=st.sampled_from([None, [], [0.5], [0.5, 0.9], [[0.5]], 0.5, [NAN], ["a"], [2.0]]),
    class_ids=st.sampled_from(
        [None, [], [1], [1, 2], [1.5], [2**24 + 1], [2**63], [NAN], [-(2**31)], [True], [1e300]]
    ),
    invalid=st.sampled_from(["raise", "drop"]),
)
def test_separate_arrays(boxes: Any, scores: Any, class_ids: Any, invalid: Any) -> None:
    """The ``boxes=``, ``scores=``, ``class_ids=`` form."""
    tracker = Tracker("bytetrack", fps=30, invalid=invalid)
    try:
        tracks = tracker.update(boxes=boxes, scores=scores, class_ids=class_ids)
    except ALLOWED:
        assert tracker.stats.frames == 0
    else:
        check(tracks, len(boxes), ())


ODD: list[Any] = [
    None,
    True,
    0,
    -1,
    2,
    10**400,
    NAN,
    INF,
    -INF,
    5e-324,
    1e308,
    1 - 2**-53,
    "1",
    "lost",
    b"raise",
    [],
    [1],
    ("lost", "lost"),
    {},
    object(),
    Fraction(1, 3),
    np.float32(0.5),
    np.int64(2),
    np.array(1.0),
    np.array([1, 2]),
    1j,
]


OPTIONS = [
    "fps",
    "invalid",
    "on_bad_time",
    "include",
    "min_iou",
    "min_score",
    "strong_score",
    "weak_score",
    "new_track_score",
    "confirm_hits",
    "max_unseen_s",
    "same_class",
    "image_size",
    "direction_weight",
    "direction_steps",
    "direction_min_shift",
    "buffers",
    "motion_steps",
    "min_similarity",
    "adapt_to_crowd",
    "edge_margin",
    "edge_unseen_s",
    "x",
]


@fuzz(EXAMPLES)
@given(
    name=st.sampled_from([*tracky.presets.PRESETS, "nope", 3, None]),
    options=st.dictionaries(st.sampled_from(OPTIONS), st.sampled_from(ODD), max_size=3),
)
def test_odd_options(name: Any, options: dict[str, Any]) -> None:
    """Options of the wrong type or value."""
    try:
        tracker = Tracker(name, **options)
        tracker.explain()
        tracks = tracker.update(PLAIN, None if "fps" in options else 1.0)
    except ALLOWED:
        return
    check(tracks, 2, tracker._include)


@pytest.mark.parametrize("timestamp", ODD, ids=range(len(ODD)))
def test_odd_timestamps(timestamp: Any) -> None:
    """Timestamps of the wrong type or value."""
    tracker = Tracker("bytetrack")
    try:
        tracks = tracker.update(PLAIN, timestamp)
    except ALLOWED:
        assert tracker.stats.frames == 0
    else:
        check(tracks, 2, ())


# Bugs that this file found.


def test_huge_integer_timestamp() -> None:
    """Too large for float64."""
    with pytest.raises(ValueError, match="timestamp must be finite"):
        Tracker("bytetrack").update(PLAIN, 10**400)


def test_a_valid_config_makes_a_tracker() -> None:
    """A value below 1 in float64 that rounds to 1 in float32."""
    config = Config(
        stages=[tracky.Match(dets="any", min_similarity=0.99999999)],
    )
    dets = as_dets([[0, 0, 10, 10, 0.9, 0], [90, 0, 99, 10, 0.9, 0]])
    tracker = Tracker(config, fps=30)
    tracker.update(dets)
    # Only an exact match has a similarity above that.
    assert tracker.update(dets + as_dets([[0] * 6, [1, 0, 0, 0, 0, 0]])).ids.tolist() == [1, 3]


def test_output_boxes_have_positive_size() -> None:
    """float32 cannot hold the edges of a narrow box far from the origin."""
    dets = as_dets([[500_000, 0, 500_000.03125, 10, 0.9, 0]])
    boxes = Tracker("bytetrack", fps=30).update(dets).boxes
    assert (boxes[:, 2:] > boxes[:, :2]).all(), boxes.tolist()


# Threads.


def crowd(n: int, seed: int) -> NDArray[np.float32]:
    """``n`` confident boxes spread over a large image."""
    corner = np.random.default_rng(seed).uniform(0, 3000, (n, 2))
    return np.c_[corner, corner + 30, np.full(n, 0.9), np.zeros(n)].astype(np.float32)


def run_together(targets: list[Callable[[], None]]) -> list[BaseException]:
    """Run each target in its own thread and return what escaped, panics included."""
    errors: list[BaseException] = []

    def guard(target: Callable[[], None]) -> None:
        try:
            target()
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=guard, args=(target,)) for target in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors


@pytest.mark.parametrize(("boxes", "calls"), [(1500, 100), (5, 5000)])
@pytest.mark.parametrize("timed_by", ["fps", "timestamp"])
def test_two_threads_on_one_tracker(timed_by: str, boxes: int, calls: int) -> None:
    """Each call gives a result or RuntimeError, nothing else.

    From 1,000 boxes the engine runs without the interpreter lock, so large
    frames really do collide. With ``fps`` the frame counter must be read while
    the engine is locked, or two calls get the same time.
    """
    fps = 30 if timed_by == "fps" else None
    tracker = Tracker("bytetrack", fps=fps, on_bad_time="raise" if fps else "skip")
    dets = crowd(boxes, 0)
    clock = iter(range(10**6))

    def hammer() -> None:
        for _ in range(calls):
            try:
                tracks = tracker.update(dets, None if fps else float(next(clock)))
            except RuntimeError as error:
                assert "already in use" in str(error)  # noqa: PT017
            else:
                if len(tracks):
                    check(tracks, boxes, ())

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)  # switch threads often
    try:
        errors = run_together([hammer, hammer])
        tracker.stats  # noqa: B018 (the tracker still works)
    finally:
        sys.setswitchinterval(old)
    assert not errors, f"{type(errors[0]).__name__}: {errors[0]}"


def test_a_call_between_tracking_and_counting_the_frame() -> None:
    """The race of the test above, forced: both frames count, each with its own time."""
    tracker = Tracker("bytetrack", fps=30)
    engine = tracker._engine
    errors: list[BaseException] = []

    class Interrupted:
        """Lets a second thread in as soon as the engine has returned."""

        def update(self, dets: NDArray[np.float32], time: float | None) -> Any:
            result = engine.update(dets, time)
            tracker._engine = engine
            errors.extend(run_together([lambda: tracker.update(PLAIN)]))
            return result

    tracker._engine = Interrupted()  # type: ignore[assignment]
    tracker.update(PLAIN)
    assert not errors, errors
    assert tracker.stats.frames == 2
    assert tracker.update(PLAIN).age_s.tolist() == pytest.approx([2 / 30] * 2)


def test_separate_trackers_in_separate_threads() -> None:
    """The same results as run one at a time."""

    def video(seed: int) -> list[list[bytes]]:
        tracker = Tracker("bytetrack", fps=30, include=("lost",))
        rng = np.random.default_rng(seed)
        dets = crowd(1100 if seed % 2 else 20, seed)
        out = []
        for _ in range(30):
            dets[:, :4] += rng.normal(0, 2, (len(dets), 1)).astype(np.float32)
            out.append(snapshot(tracker.update(dets[rng.random(len(dets)) < 0.9])))
        return out

    alone = [video(seed) for seed in range(4)]
    together: dict[int, list[list[bytes]]] = {}

    def run(seed: int) -> None:
        together[seed] = video(seed)

    assert not run_together([lambda seed=seed: run(seed) for seed in range(4)])
    assert [together[seed] for seed in range(4)] == alone


def cameras() -> st.SearchStrategy[Any]:
    """Nothing, plausible motions, and hostile values in any shape and type."""
    number = st.sampled_from(SPECIAL) | st.floats()
    motion = st.builds(
        lambda scale, dx, dy: [[scale, 0.0, dx], [0.0, scale, dy]],
        st.floats(0.1, 10),
        st.floats(-1e5, 1e5),
        st.floats(-1e5, 1e5),
    )
    grid = st.lists(st.lists(number, max_size=4), max_size=4)
    odd = st.sampled_from([(), "abc", True, 1j, {}, [[1, 2, 3], []]])
    return st.none() | motion | grid | st.lists(number, max_size=8) | odd


@fuzz(EXAMPLES)
@given(
    name=st.sampled_from(list(tracky.presets.PRESETS)),
    video=st.lists(st.tuples(frames, steps, cameras()), min_size=1, max_size=12),
    on_bad_time=st.sampled_from(["raise", "skip"]),
)
def test_camera_streams(name: str, video: list[tuple[Any, float, Any]], on_bad_time: str) -> None:
    """Hostile camera values: valid output or a clean error, and a refused call leaves no trace.

    ``twin`` sees every call that ``tracker`` accepted, skipped ones included, with the
    same matrix.
    """
    options: dict[str, Any] = {"on_bad_time": on_bad_time, "image_size": (2000, 2000)}
    tracker, twin = Tracker(name, **options), Tracker(name, **options)
    time = accepted = 0.0
    for frame, step, camera in video:
        time += step
        dets = as_dets(frame)
        before = dets.tobytes()
        stats = tracker.stats
        try:
            tracks = tracker.update(dets, time, camera=camera)
        except ALLOWED:
            assert tracker.stats == stats, "a refused frame changed the counters"
            if not (math.isfinite(time) and time > accepted):
                time = accepted
            continue
        finally:
            assert dets.tobytes() == before, "the input was modified"
        check(tracks, len(dets), ())
        assert snapshot(twin.update(dets, time, camera=camera)) == snapshot(tracks)
        accepted = time
    assert tracker.stats == twin.stats


# Appearance. Embeddings are random in shape and value; a refused frame leaves no trace.

EMBEDDING_VALUES = [NAN, INF, -INF, 0.0, -0.0, 1e-45, -1e-45, 1e-38, 1.0, -1.0, 3.4e38, -3.4e38]
embedding_value = st.sampled_from(EMBEDDING_VALUES) | st.floats(-3, 3, allow_nan=False)


@st.composite
def embedding_matrices(draw: st.DrawFn, rows: int) -> NDArray[np.float32]:
    """Mostly ``[rows, width]``, sometimes the wrong number of rows or a flat array."""
    width = draw(st.sampled_from([0, 1, 2, 3, 8, 9]))
    count = draw(st.sampled_from([rows, rows, rows, rows + 1, max(rows - 1, 0)]))
    values = draw(st.lists(embedding_value, min_size=count * width, max_size=count * width))
    array = np.array(values, dtype=np.float32)
    return array.reshape(count, width) if count * width == len(values) else array


@st.composite
def appearance_videos(draw: st.DrawFn) -> list[tuple[list[list[float]], Any]]:
    """Short videos of rows, each frame with embeddings that are usually right."""
    video = []
    for _ in range(draw(st.integers(1, 8))):
        rows = [
            draw(
                st.one_of(
                    plausible_rows(),
                    st.builds(spoil, plausible_rows(), st.integers(0, 5), anything),
                )
            )
            for _ in range(draw(st.integers(0, 6)))
        ]
        embeddings = draw(st.one_of(st.none(), embedding_matrices(len(rows))))
        video.append((rows, embeddings))
    return video


@fuzz(EXAMPLES)
@given(
    preset=st.sampled_from(["botsort", "deepocsort"]),
    video=appearance_videos(),
    invalid=st.sampled_from(["raise", "drop"]),
)
def test_embeddings_are_tracked_or_refused_and_refusals_leave_no_trace(
    preset: str, video: list[tuple[list[list[float]], Any]], invalid: str
) -> None:
    """Valid output or a clean refusal, and a refused embedding leaves no trace."""
    options: dict[str, Any] = {"appearance": True} if preset == "botsort" else {}
    tracker = Tracker(preset, fps=30, invalid=invalid, **options)
    twin = Tracker(preset, fps=30, invalid=invalid, **options)
    for rows, embeddings in video:
        dets = as_dets(rows)
        stats = tracker.stats
        try:
            tracks = tracker.update(dets, embeddings=embeddings)
        except ALLOWED:
            assert tracker.stats == stats, "a refused frame changed the counters"
            continue
        check(tracks, len(dets), ())
        assert snapshot(twin.update(dets, embeddings=embeddings)) == snapshot(tracks)


@pytest.mark.parametrize("value", [NAN, INF, -INF])
def test_a_non_finite_embedding_is_named_and_changes_nothing(value: float) -> None:
    """NaN and infinite embeddings are refused by name, and nothing changes."""
    tracker = Tracker("deepocsort", fps=30)
    with pytest.raises(ValueError, match="embeddings"):
        tracker.update([[0, 0, 10, 10, 0.9, 0]], embeddings=[[1.0, value]])
    assert tracker.stats.frames == 0


def test_huge_and_tiny_embeddings_are_scaled_not_overflowed() -> None:
    """Values near the limits of float32 are scaled, not overflowed."""
    tracker = Tracker("deepocsort", fps=30)
    tracker.update(
        [[0, 0, 10, 10, 0.9, 0]],
        embeddings=np.array([[1.5e38, 2e38]], dtype=np.float32),
    )
    tracker.update(
        [[0, 0, 10, 10, 0.9, 0]],
        embeddings=np.array([[3e-40, 4e-40]], dtype=np.float32),
    )
    ((_, memory),) = tracker._engine._memory()
    assert memory is not None
    assert np.allclose(memory, [0.6, 0.8], atol=1e-5)
