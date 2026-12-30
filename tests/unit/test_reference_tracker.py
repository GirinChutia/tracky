"""The rules of the reference engine, one by one."""

# Test helpers pass values of many types through.
# ruff: noqa: ANN401

import math
from typing import Any, NamedTuple

import numpy as np
import pytest

from reference.tracker import Observation, ReferenceEngine, checked_camera, direction_angle

IOU = [(0, 0.0)]
STRONG, WEAK, ANY = 1, 2, 3
TENTATIVE, CONFIRMED, LOST, ALL = 1, 2, 4, 7
MOTION = (0, [0.35, 0.75, 0.05, 0.05, 1.0])


def match(
    dets: int,
    tracks: int,
    terms: list[tuple[int, float]],
    minimum: float,
    *,
    step: float = 0.0,
    prefer: tuple[tuple[int, float, float, float], ...] = (),
) -> tuple[Any, ...]:
    """A stage of the native interface."""
    return (dets, tracks, terms, minimum, step, list(prefer))


def engine(**changes: Any) -> ReferenceEngine:
    settings: dict[str, Any] = {
        "strong": 0.6,
        "weak": 0.1,
        "new_track": 0.6,
        "strong_per_tenfold": 0.0,
        "new_track_per_tenfold": 0.0,
        "motion": MOTION,
        "replay_gaps": False,
        "edge_margin": 0.0,
        "edge_unseen_s": 1.0,
        "stages": [match(STRONG, ALL, IOU, 0.2), match(WEAK, ALL, IOU, 0.2)],
        "confirm_hits": 1,
        "max_unseen_s": 1.0,
        "max_tracks": 10,
        "same_class": True,
        "include": TENTATIVE | LOST,
        "drop_invalid": False,
        "skip_bad_time": False,
    }
    return ReferenceEngine(**settings | changes)


def box(x: float = 0, score: float = 0.9, class_id: float = 0) -> list[float]:
    """A 100 x 100 box with its left edge at ``x``."""
    return [x, 0, x + 100, 100, score, class_id]


class Out(NamedTuple):
    """The engine's output as lists."""

    ids: list[int]
    boxes: list[list[float]]
    scores: list[float]
    classes: list[int]
    index: list[int]
    states: list[int]
    age: list[float]
    unseen: list[float]


def step(subject: ReferenceEngine, time: float, *rows: list[float]) -> Out:
    result = subject.update(np.array(rows, np.float32).reshape(-1, 6), time)
    return Out(*(array.tolist() for array in result))


def stats(subject: ReferenceEngine) -> dict[str, int]:
    names = (
        "frames",
        "skipped",
        "invalid",
        "ignored",
        "started",
        "evicted",
        "refused",
        "embedder_calls",
        "embedded_boxes",
    )
    return dict(zip(names, subject.stats(), strict=True))


@pytest.mark.parametrize(("score", "starts"), [(0.6, False), (0.61, True), (0.3, False)])
def test_new_track_needs_a_score_above_the_limits(score: float, starts: bool) -> None:
    assert bool(step(engine(), 0, box(score=score)).ids) == starts


def test_new_track_limit_is_separate_and_strict() -> None:
    subject = engine(new_track=0.8)
    assert step(subject, 0, box(score=0.8)).ids == []
    assert step(subject, 1, box(score=0.81)).ids == [1]


def test_weak_detection_never_starts_a_track() -> None:
    assert step(engine(new_track=0.0), 0, box(score=0.5)).ids == []


@pytest.mark.parametrize(("score", "ignored"), [(0.1, 1), (0.11, 0)])
def test_weak_limit_is_strict(score: float, ignored: int) -> None:
    subject = engine()
    step(subject, 0, box())
    out = step(subject, 0.1, box(score=score))
    assert stats(subject)["ignored"] == ignored
    assert out.states == [2 if ignored else 1]


@pytest.mark.parametrize(("score", "state"), [(0.6, 2), (0.61, 1)])
def test_strong_limit_is_strict(score: float, state: int) -> None:
    subject = engine(stages=[match(STRONG, ALL, IOU, 0.2)])
    step(subject, 0, box())
    assert step(subject, 0.1, box(score=score)).states == [state]


@pytest.mark.parametrize(("score", "state"), [(0.75, 2), (0.76, 1)])
def test_similarity_limit_is_strict(score: float, state: int) -> None:
    # The boxes are identical, so IoU is 1 and the similarity is the score.
    subject = engine(stages=[match(STRONG, ALL, [(0, 0.0), (1, 0.0)], 0.75)])
    step(subject, 0, box())
    assert step(subject, 0.1, box(score=score)).states[0] == state


def test_buffer_and_score_terms() -> None:
    apart = box(110)
    for stages, ids in [
        ([match(STRONG, ALL, IOU, 0.0)], [1, 2]),
        ([match(STRONG, ALL, [(0, 0.5)], 0.0)], [1]),
        ([match(STRONG, ALL, [(0, 0.5), (1, 0.0)], 0.99)], [1, 2]),
    ]:
        subject = engine(stages=stages)
        step(subject, 0, box())
        assert step(subject, 0.1, apart).ids == ids


def test_matching_maximises_the_total() -> None:
    # Greedy would give the first track the detection at 10 and strand the second.
    subject = engine()
    step(subject, 0, box(0), box(40))
    out = step(subject, 0.1, box(10), box(-30))
    assert out.ids == [1, 2]
    assert out.index == [1, 0]


def test_stages_run_in_order_on_what_is_left() -> None:
    subject = engine()
    step(subject, 0, box())
    out = step(subject, 0.1, box(score=0.5), box(10, score=0.9))
    # Stage one takes the strong box although the weak one overlaps more.
    assert (out.ids, out.index) == ([1], [1])


def test_stage_sees_only_its_detections_and_states() -> None:
    subject = engine(stages=[match(ANY, CONFIRMED, IOU, 0.2)])
    step(subject, 0, box())
    assert step(subject, 0.1, box(score=0.5)).states == [1]
    step(subject, 0.2)
    out = step(subject, 0.3, box())  # the lost track is not offered to the stage
    assert (out.ids, out.states) == ([1, 2], [2, 1])


def test_states_are_those_of_the_start_of_the_frame() -> None:
    # A track that the first stage misses stays confirmed for the second.
    subject = engine(stages=[match(STRONG, ALL, IOU, 0.2), match(WEAK, CONFIRMED, IOU, 0.2)])
    step(subject, 0, box())
    assert step(subject, 0.1, box(score=0.5)).states == [1]


@pytest.mark.parametrize(("same_class", "ids"), [(True, [1, 2]), (False, [1])])
def test_same_class(same_class: bool, ids: list[int]) -> None:
    subject = engine(same_class=same_class)
    step(subject, 0, box(class_id=1))
    out = step(subject, 0.1, box(class_id=2))
    assert out.ids == ids
    assert out.classes[-1] == 2


def test_match_updates_the_track() -> None:
    subject = engine()
    step(subject, 0, box(), box(500))
    out = step(subject, 0.5, box(510, score=0.8, class_id=0), box(5, score=0.7))
    assert out.index == [1, 0]
    assert out.scores == pytest.approx([0.7, 0.8])
    assert out.age == [0.5, 0.5]
    assert out.unseen == [0, 0]
    assert 0 < out.boxes[0][0] < 5  # filtered, between prediction and detection


def test_velocity_is_learnt() -> None:
    subject = engine()
    for frame in range(20):
        step(subject, frame / 10, box(frame * 5))
    out = step(subject, 2.0)
    assert out.boxes[0][0] == pytest.approx(100, abs=1)


def test_confirmation_counts_the_first_detection() -> None:
    subject = engine(confirm_hits=3)
    assert [step(subject, t, box()).states for t in range(3)] == [[0], [0], [1]]


def test_confirm_at_once_with_one_hit() -> None:
    assert step(engine(), 0, box()).states == [1]


def test_tentative_track_is_removed_at_a_miss() -> None:
    subject = engine(confirm_hits=2)
    step(subject, 0, box())
    assert step(subject, 0.1).ids == []
    assert step(subject, 0.2, box()).ids == [2]


def test_lost_track_returns_as_confirmed() -> None:
    subject = engine(confirm_hits=2)
    step(subject, 0, box())
    step(subject, 0.1, box())
    out = step(subject, 0.2)
    assert (out.states, out.index) == ([2], [-1])
    out = step(subject, 0.3, box())
    assert (out.ids, out.states) == ([1], [1])


@pytest.mark.parametrize(("time", "kept"), [(1.0, True), (1.0 + 5e-7, True), (1.001, False)])
def test_lost_track_is_removed_after_max_unseen(time: float, kept: bool) -> None:
    subject = engine()
    step(subject, 0, box())
    step(subject, 0.5)
    assert bool(step(subject, time).ids) == kept


def test_zero_max_unseen_removes_at_the_first_miss() -> None:
    subject = engine(max_unseen_s=0)
    step(subject, 0, box())
    assert step(subject, 1e-7).ids == []


def test_new_tracks_follow_the_input_order() -> None:
    out = step(engine(), 0, box(500), box(0), box(1000))
    assert (out.ids, out.index) == ([1, 2, 3], [0, 1, 2])


def test_full_storage_evicts_the_longest_unseen_lost_track() -> None:
    subject = engine(max_tracks=3, max_unseen_s=100)
    step(subject, 0, box(0), box(1000), box(2000))
    step(subject, 1, box(0), box(1000))  # 3 is lost first
    step(subject, 2, box(0))
    out = step(subject, 3, box(0), box(3000))
    assert out.ids == [1, 2, 4]
    assert stats(subject)["evicted"] == 1


def test_eviction_tie_takes_the_lowest_id() -> None:
    subject = engine(max_tracks=2)
    step(subject, 0, box(0), box(1000))
    assert step(subject, 0.1, box(3000)).ids == [2, 3]


def test_full_storage_without_lost_tracks_refuses() -> None:
    subject = engine(max_tracks=1)
    out = step(subject, 0, box(0), box(1000))
    assert out.ids == [1]
    assert stats(subject) == stats(subject) | {"started": 1, "refused": 1, "evicted": 0}


def test_removal_makes_room_before_new_tracks() -> None:
    subject = engine(max_tracks=1, max_unseen_s=0)
    step(subject, 0, box(0))
    assert step(subject, 1, box(1000)).ids == [2]
    assert stats(subject)["evicted"] == 0


def test_output_holds_confirmed_and_included_states() -> None:
    for include, ids in [(0, [1]), (LOST, [1, 2]), (TENTATIVE, [1, 3])]:
        subject = engine(include=include, confirm_hits=2)
        step(subject, 0, box(0), box(1000))
        step(subject, 0.1, box(0), box(1000))
        assert step(subject, 0.2, box(0), box(2000)).ids == ids


@pytest.mark.parametrize(
    "row",
    [
        [0, 0, np.nan, 1, 0.9, 0],
        [0, 0, 1, 1, np.inf, 0],
        [1, 0, 1, 1, 0.9, 0],
        [0, 1, 1, 1, 0.9, 0],
        [0, 0, 2e6, 1, 0.9, 0],
        [-2e6, 0, 1, 1, 0.9, 0],
        [0, 0, 1, 1, 1.5, 0],
        [0, 0, 1, 1, -0.5, 0],
        [0, 0, 1, 1, 0.9, 0.5],
        [0, 0, 1, 1, 0.9, 2**25],
    ],
)
def test_invalid_detections(row: list[float]) -> None:
    with pytest.raises(ValueError, match=r"dets\[1\] is not a valid .*invalid='drop'"):
        step(engine(), 0, box(), row)
    subject = engine(drop_invalid=True)
    assert step(subject, 0, row, box()).index == [1]
    assert stats(subject)["invalid"] == 1


def test_negative_coordinates_and_class_are_valid() -> None:
    out = step(engine(), 0, [-500, -500, -400, -400, 1.0, -3])
    assert out.classes == [-3]


@pytest.mark.parametrize(
    ("dets", "time"),
    [
        (np.zeros((1, 5), np.float32), 1.0),
        (np.zeros(6, np.float32), 1.0),
        (np.zeros((1, 6), np.float32), 1.0),  # an invalid box
        (np.zeros((0, 6), np.float32), float("nan")),
        (np.zeros((0, 6), np.float32), float("inf")),
        (np.zeros((0, 6), np.float32), 0.0),
    ],
)
def test_rejected_frame_changes_nothing(dets: np.ndarray[Any, Any], time: float) -> None:
    subject = engine()
    step(subject, 0, box())
    before = stats(subject)
    with pytest.raises(ValueError, match=r"dets|timestamp"):
        subject.update(dets, time)
    assert stats(subject) == before
    out = step(subject, 0.5)
    assert (out.ids, out.states, out.unseen) == ([1], [2], [0.5])


def test_skipped_frame() -> None:
    subject = engine(skip_bad_time=True)
    step(subject, 1, box())
    # Skipped before the detections are looked at.
    assert step(subject, 1, [0, 0, 0, 0, 9, 0]).ids == []
    assert stats(subject) == stats(subject) | {"frames": 1, "skipped": 1, "invalid": 0}
    assert step(subject, 2, box()).age == [1]
    with pytest.raises(ValueError, match="finite"):
        step(subject, float("nan"))


def test_reset() -> None:
    subject = engine()
    step(subject, 5, box())
    subject.reset()
    out = step(subject, 0, box())
    assert (out.ids, out.age) == ([2], [0])
    assert stats(subject)["frames"] == 2


@pytest.mark.parametrize("gap", [1e7, 1e30, 1e300])
def test_unusable_predictions_are_removed(gap: float) -> None:
    subject = engine(max_unseen_s=1e308)
    for frame in range(5):
        step(subject, frame / 10, box(frame * 5))
    assert step(subject, gap).ids == []


def test_a_box_beyond_the_limit_is_removed() -> None:
    subject = engine(max_unseen_s=1e9)
    for frame in range(5):
        assert step(subject, frame / 10, box(frame * 50)).ids == [1]
    assert step(subject, 1e4).ids == []  # about 5e6 px away


def test_shrinking_size_stops_at_the_minimum() -> None:
    subject = engine(max_unseen_s=100)
    for frame in range(5):
        width = 100 - frame * 20
        step(subject, frame / 10, [0, 0, width, width, 0.9, 0])
    x1, y1, x2, y2 = step(subject, 10).boxes[0]
    assert x2 - x1 == pytest.approx(0.01, abs=1e-4)
    assert y2 - y1 == pytest.approx(0.01, abs=1e-4)


def test_input_is_not_modified_and_output_is_owned() -> None:
    subject = engine()
    given = np.array([box()], np.float32)
    first = subject.update(given, 0)
    ids = first[0].copy()
    step(subject, 1, box(500))
    np.testing.assert_array_equal(given, np.array([box()], np.float32))
    np.testing.assert_array_equal(first[0], ids)
    assert [a.dtype for a in first] == [
        np.int64,
        np.float32,
        np.float32,
        np.int32,
        np.int32,
        np.uint8,
        np.float32,
        np.float32,
    ]


# The motion trackers' rules. A `box(x)` has its centre at (x + 50, 50).

BUFFERED_LAST_SEEN = [(2, 0.5)]
LAST_SEEN = [(2, 0.0)]
BBSI = [(3, 0.0)]
STATIONARY: tuple[int, list[float]] = (2, [])


def average(steps: int) -> tuple[int, list[float]]:
    return (1, [steps])


def one_stage(terms: list[tuple[int, float]] = IOU, minimum: float = 0.2, **kw: Any) -> list[Any]:
    return [match(STRONG, ALL, terms, minimum, **kw)]


def test_observations_are_the_matched_boxes_latest_first() -> None:
    subject = engine(motion=STATIONARY)
    step(subject, 0, box(0))
    step(subject, 1)  # a miss adds none
    step(subject, 2, box(10))
    observations = subject.tracks[0].observations
    assert [(o.box[0], o.time) for o in observations] == [(10, 2), (0, 0)]


@pytest.mark.parametrize(
    ("steps", "x_after_one_second"),
    [
        (1, 70),  # from o[1]: (40 - 10) / 1 s = 30 px/s
        (2, 60),  # from o[2]: (40 - 0) / 2 s = 20 px/s
        (5, 60),  # only two steps exist
    ],
)
def test_average_velocity(steps: int, x_after_one_second: float) -> None:
    subject = engine(motion=average(steps), max_unseen_s=100)
    for time, x in enumerate((0, 10, 40)):
        out = step(subject, time, box(x))
        assert out.ids == [1]
        assert out.boxes[0] == [x, 0, x + 100, 100]  # a match gives the detection
    assert step(subject, 3).boxes[0] == [x_after_one_second, 0, x_after_one_second + 100, 100]


def test_average_velocity_with_one_observation_is_zero() -> None:
    subject = engine(motion=average(5), max_unseen_s=100)
    step(subject, 0, box(7))
    assert step(subject, 10).boxes[0] == [7, 0, 107, 100]


def test_average_velocity_divides_by_time_not_by_steps() -> None:
    subject = engine(motion=average(1), max_unseen_s=100)
    step(subject, 0, box(0))
    step(subject, 1)
    step(subject, 2, box(40))  # 40 px in 2 s
    assert step(subject, 3).boxes[0][0] == 60


def test_average_velocity_of_sizes_stops_at_the_smallest_size() -> None:
    subject = engine(motion=average(1), max_unseen_s=100, stages=one_stage(minimum=0.0))
    step(subject, 0, [0, 0, 100, 100, 0.9, 0])
    step(subject, 1, [30, 40, 70, 60, 0.9, 0])  # centre (50, 50), now 40 x 20
    # -60 and -80 px/s: 1/8 s later 32.5 x 10.
    assert step(subject, 1.125).boxes[0] == [33.75, 45, 66.25, 55]
    x1, y1, x2, y2 = step(subject, 3).boxes[0]
    assert (x2 - x1, y2 - y1) == pytest.approx((0.01, 0.01), abs=1e-5)


def test_stationary() -> None:
    subject = engine(motion=STATIONARY, max_unseen_s=100)
    step(subject, 0, box(0))
    assert step(subject, 1, box(30)).boxes[0] == [30, 0, 130, 100]
    assert step(subject, 100).boxes[0] == [30, 0, 130, 100]


def replayed(replay: bool, frames: list[tuple[float, list[float] | None]]) -> list[float]:
    subject = engine(replay_gaps=replay, max_unseen_s=100)
    for time, row in frames:
        out = step(subject, time, *([] if row is None else [row]))
        assert out.ids == [1]
    return out.boxes[0]


def square(x: float, size: float) -> list[float]:
    return [x, 0, x + size, size, 0.9, 0]


@pytest.mark.parametrize("missed", [1, 3])
def test_replay_is_the_filter_fed_the_straight_line(missed: int) -> None:
    # Centre and size go from those of o[0] to those of the new detection in equal
    # parts, so feeding those boxes as real frames gives the same filter.
    # Times are multiples of 1/4, exact in float32.
    steps = missed + 1
    start: list[tuple[float, list[float] | None]] = [(0, box(0)), (0.25, box(10))]
    first, last = (60.0, 50.0, 100.0), (110.0, 70.0, 140.0)  # cx, cy, size
    end = 0.25 + steps * 0.25
    new = [40.0, 0.0, 180.0, 140.0, 0.9, 0.0]
    virtual: list[tuple[float, list[float] | None]] = []
    for i in range(1, steps):
        cx, cy, size = (a + (b - a) * i / steps for a, b in zip(first, last, strict=True))
        row = [cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2, 0.9, 0]
        virtual.append((0.25 + i * 0.25, row))
    gap: list[tuple[float, list[float] | None]] = [(time, None) for time, _ in virtual]
    got = replayed(True, [*start, *gap, (end, new)])
    assert got == pytest.approx(replayed(False, [*start, *virtual, (end, new)]), abs=1e-4)
    assert got != pytest.approx(replayed(False, [*start, *gap, (end, new)]), abs=1e-2)


def test_replay_steps_are_equal_whatever_the_times_of_the_missed_frames() -> None:
    def run(times: tuple[float, float]) -> list[float]:
        frames: list[tuple[float, list[float] | None]] = [(0, box(0)), (0.25, box(10))]
        frames += [(times[0], None), (times[1], None), (1.0, box(60))]
        return replayed(True, frames)

    assert run((0.5, 0.75)) == pytest.approx(run((0.3, 0.95)), abs=1e-3)


def test_replay_without_a_miss_changes_nothing() -> None:
    frames: list[tuple[float, list[float] | None]] = [(t, box(t * 40)) for t in range(5)]
    assert replayed(True, frames) == replayed(False, frames)


def test_an_absurd_gap_keeps_the_ordinary_state() -> None:
    # The replay over 1e10 seconds is not finite as float32, so the track keeps its
    # ordinary prediction and the new box is applied as an ordinary correction. Its
    # state is then the same as with replay_gaps off.
    def run(replay_gaps: bool) -> ReferenceEngine:
        subject = engine(replay_gaps=replay_gaps, max_unseen_s=1e308, stages=one_stage(minimum=0.0))
        step(subject, 0, [0, 0, 1.5, 1.5, 0.9, 0])
        step(subject, 1e10)
        out = step(subject, 2e10, [0, 0, 1e5, 1e5, 0.9, 0])
        assert out.index == [0]
        return subject

    got, plain = run(True).tracks[0], run(False).tracks[0]
    assert np.isfinite(plain.x).all()
    assert np.array_equal(got.x, plain.x)
    assert np.array_equal(got.p, plain.p)


def test_skipped_frames_are_not_replayed() -> None:
    def run(repeat: bool) -> list[float]:
        subject = engine(replay_gaps=True, max_unseen_s=100, skip_bad_time=True)
        step(subject, 0, box(0))
        step(subject, 0.25)
        if repeat:
            step(subject, 0.25)
        return step(subject, 0.5, box(30)).boxes[0]

    assert run(True) == run(False)


def test_replay_takes_at_most_1000_steps() -> None:
    # 1002 missed frames in 1.001 s are replayed as 1000 steps of 1.001 / 1001 = 1 ms.
    subject = engine(replay_gaps=True, max_unseen_s=100)
    step(subject, 0, box(0))
    for i in range(1002):
        step(subject, (i + 1) / 1003)
    got = step(subject, 1.001, box(50)).boxes[0]

    virtual = engine(replay_gaps=False, max_unseen_s=100)
    step(virtual, 0, box(0))
    for i in range(1, 1002):
        out = step(virtual, i / 1000, box(50 * i / 1001))
    assert got == pytest.approx(out.boxes[0], abs=1e-3)


@pytest.mark.parametrize(("terms", "ids"), [(IOU, [1, 2]), (LAST_SEEN, [1])])
def test_last_seen_compares_with_the_last_observation(
    terms: list[tuple[int, float]], ids: list[int]
) -> None:
    # 60 px/s, so at t = 2 the predicted left edge is 120 and o[0] is at 60. A
    # detection at 40 has IoU 20 / 180 with the first and 80 / 120 with the second.
    subject = engine(motion=average(1), max_unseen_s=100, stages=one_stage(terms))
    step(subject, 0, box(0))
    assert step(subject, 1, box(60)).ids == [1]
    assert step(subject, 2, box(40)).ids == ids


@pytest.mark.parametrize(("terms", "ids"), [(LAST_SEEN, [1, 2]), (BUFFERED_LAST_SEEN, [1])])
def test_last_seen_is_buffered(terms: list[tuple[int, float]], ids: list[int]) -> None:
    # Grown by half their size, [0, 100] and [170, 270] become [-50, 150] and
    # [120, 320]: IoU 30 / 370.
    subject = engine(stages=one_stage(terms, 0.05))
    step(subject, 0, box(0))
    assert step(subject, 1, box(170)).ids == ids


@pytest.mark.parametrize(("minimum", "ids"), [(0.49, [1]), (0.5, [1, 2])])
def test_bbsi_stage(minimum: float, ids: list[int]) -> None:
    # The pair worked out by hand in test_reference_geometry: BBSI is exactly 0.5.
    subject = engine(motion=STATIONARY, stages=one_stage(BBSI, minimum))
    step(subject, 0, [0, 0, 4, 4, 0.9, 0])
    assert step(subject, 1, [2, 0, 8, 4, 0.9, 0]).ids == ids


@pytest.mark.parametrize(("score", "state"), [(0.75, 2), (0.76, 1)])
def test_score_multiplies_bbsi(score: float, state: int) -> None:
    subject = engine(motion=STATIONARY, stages=one_stage([(3, 0.0), (1, 0.0)], 0.75))
    step(subject, 0, box())
    assert step(subject, 1, box(score=score)).states[0] == state


def observations(*centres: tuple[float, float]) -> list[Observation]:
    """``o[0], o[1], ...`` with these box centres."""
    return [
        Observation(np.array([x - 1, y - 1, x + 1, y + 1], np.float64), -i)
        for i, (x, y) in enumerate(centres)
    ]


def detection(x: float, y: float) -> np.ndarray[Any, Any]:
    return np.array([x - 1, y - 1, x + 1, y + 1], np.float64)


@pytest.mark.parametrize(
    ("steps", "det", "expected"),
    [
        # Track (0, 10) from o[1]; pair (10, -10) from o[0].
        (1, (20, 0), 3 * math.pi / 4),
        # Track (10, 10) from o[2]; pair (10, 0) from o[1].
        (2, (20, 0), math.pi / 4),
        # Only o[3] exists: track (60, 10), pair (70, 0).
        (30, (20, 0), math.atan(1 / 6)),
        (1, (10, 10), 0),  # the pair does not move
    ],
)
def test_direction_angle(steps: int, det: tuple[float, float], expected: float) -> None:
    past = observations((10, 10), (10, 0), (0, 0), (-50, 0))
    assert direction_angle(past, detection(*det), steps) == pytest.approx(expected)


def test_direction_angle_is_zero_without_two_places() -> None:
    assert direction_angle(observations((0, 0)), detection(-9, 0), 3) == 0
    still = observations((5, 5), (5, 5), (0, 0))
    assert direction_angle(still, detection(-9, 0), 1) == 0  # the track did not move


def wide(*centres: tuple[float, float]) -> list[Observation]:
    """Like ``observations``, but boxes 20 wide and 2 high."""
    return [
        Observation(np.array([x - 10, y - 1, x + 10, y + 1], np.float64), -i)
        for i, (x, y) in enumerate(centres)
    ]


def wide_detection(x: float, y: float) -> np.ndarray[Any, Any]:
    return np.array([x - 10, y - 1, x + 10, y + 1], np.float64)


@pytest.mark.parametrize(
    ("min_shift", "expected"),
    [
        (0.0, math.pi),  # the track moved 0.5, which is 0.25 of its 2 wide box
        (0.3, 0.0),  # 0.25 is below 0.3, so the track has no direction
    ],
)
def test_direction_angle_drops_a_short_track_direction(min_shift: float, expected: float) -> None:
    past = observations((0.5, 0), (0, 0))
    got = direction_angle(past, detection(-9, 0), 1, min_shift)
    assert got == pytest.approx(expected)


@pytest.mark.parametrize(
    ("min_shift", "expected"),
    [
        (0.0, math.pi / 2),  # the pair moved 0.2, which is 0.1 of its box
        (0.3, 0.0),  # 0.1 is below 0.3, so the pair has no direction
    ],
)
def test_direction_angle_drops_a_short_pair_direction(min_shift: float, expected: float) -> None:
    past = observations((10, 0), (0, 0))
    got = direction_angle(past, detection(10, 0.2), 1, min_shift)
    assert got == pytest.approx(expected)


@pytest.mark.parametrize(
    ("min_shift", "expected"),
    [
        (0.5, math.pi / 2),  # both directions are exactly 0.5 long, so both count
        (0.51, 0.0),  # just above, so the track has none
    ],
)
def test_direction_angle_counts_a_length_exactly_at_the_limit(
    min_shift: float, expected: float
) -> None:
    past = observations((1, 0), (0, 0))
    got = direction_angle(past, detection(1, 1), 1, min_shift)
    assert got == pytest.approx(expected)


@pytest.mark.parametrize(
    ("track", "detection_centre", "expected"),
    [
        # 4 px along a 20 by 2 box is 0.2 widths, so no direction.
        (((4, 0), (0, 0)), (4, 9), 0.0),
        # 4 px up is 2 heights, so the direction counts; the pair is 0.45 widths.
        (((0, 4), (0, 0)), (-9, 4), math.pi / 2),
    ],
)
def test_direction_angle_scales_x_by_width_and_y_by_height(
    track: tuple[tuple[float, float], ...],
    detection_centre: tuple[float, float],
    expected: float,
) -> None:
    got = direction_angle(wide(*track), wide_detection(*detection_centre), 1, 0.3)
    assert got == pytest.approx(expected)


@pytest.mark.parametrize(
    ("per_radian", "minimum", "owner"),
    [
        (0.0, 0.2, 2),  # no preference: the larger IoU
        (0.2, 0.2, 1),  # 0.724 beats 0.754 - 0.2 pi, which is below 0.126
        (0.2, 0.75, 2),  # track 1's pair is not allowed, whatever its value
    ],
)
def test_direction_in_the_assignment(per_radian: float, minimum: float, owner: int) -> None:
    # Both tracks move right; o[0] is at 10 and 40. The detection at 26 has IoU
    # 84 / 116 with track 1, onward for it, and 86 / 114 with track 2, backward.
    prefer = ((0, per_radian, 1.0, 0.0),)  # (Direction, per_radian, steps, min_shift)
    stages = one_stage(minimum=minimum, prefer=prefer)
    subject = engine(motion=STATIONARY, stages=stages, max_unseen_s=100)
    step(subject, 0, box(0), box(30))
    assert step(subject, 1, box(10), box(40)).index == [0, 1]
    out = step(subject, 2, box(26))
    assert dict(zip(out.ids, out.index, strict=True))[owner] == 0
    assert sorted(out.index) == [-1, 0]


def limits(objects: int, terms: list[tuple[int, float]] = IOU, **steps: float) -> Any:
    subject = engine(
        strong=0.5,
        weak=0.25,
        new_track=0.75,
        strong_per_tenfold=steps.get("strong", 0),
        new_track_per_tenfold=steps.get("new_track", 0),
        stages=one_stage(terms, 0.5, step=steps.get("minimum", 0)),
    )
    got = subject.adapted_limits(objects)
    return [got.strong, got.new_track, got.min_similarity[0]]


@pytest.mark.parametrize(
    ("objects", "expected"),
    [
        (0, [0.5, 0.75, 0.5]),  # counts as 1
        (1, [0.5, 0.75, 0.5]),
        (10, [0.4, 0.85, 0.55]),
        (100, [0.3, 0.95, 0.6]),
    ],
)
def test_per_tenfold(objects: int, expected: list[float]) -> None:
    got = limits(objects, strong=-0.1, new_track=0.1, minimum=0.05)
    assert got == pytest.approx(expected, abs=1e-7)
    assert got == [float(np.float32(value)) for value in got]


def test_per_tenfold_clamps() -> None:
    assert limits(10, strong=-1, new_track=-1, minimum=-1) == [0.25, 0.25, 0]
    assert limits(10, strong=1, new_track=1, minimum=1) == [1, 1, 1 - 2**-24]
    # new_track stays at or above the adapted strong level, not the configured one.
    assert limits(10, strong=0.375, new_track=-1)[:2] == [0.875, 0.875]
    assert limits(10, BBSI, minimum=-1)[2] == float(np.float32(1 / 3))


@pytest.mark.parametrize(
    ("other_score", "starts"),
    [
        (0.3, True),  # nine weak objects count: strong and new_track become 0.4
        (0.05, False),  # ignored detections do not count
    ],
)
def test_per_tenfold_counts_the_detections_above_weak(other_score: float, starts: bool) -> None:
    subject = engine(strong_per_tenfold=-0.2, new_track_per_tenfold=-0.2, drop_invalid=True)
    others = [box(200 * i, score=other_score) for i in range(1, 10)]
    invalid = [0, 0, 0, 0, 0.9, 0]
    assert bool(step(subject, 0, box(score=0.5), invalid, *others).ids) == starts


def edge_engine(**changes: Any) -> ReferenceEngine:
    """The outer quarter of 400 x 200: 100 px at the sides, 50 px at top and bottom."""
    settings: dict[str, Any] = {
        "motion": STATIONARY,
        "edge_margin": 0.25,
        "image_size": (400.0, 200.0),
        "edge_unseen_s": 0.5,
        "max_unseen_s": 2.0,
    }
    return engine(**settings | changes)


def at(cx: float, cy: float) -> list[float]:
    return [cx - 10, cy - 10, cx + 10, cy + 10, 0.9, 0]


@pytest.mark.parametrize(
    ("cx", "cy", "near"),
    [
        (99.5, 100, True),
        (100, 100, False),
        (300, 100, False),
        (300.5, 100, True),
        (200, 49.5, True),
        (200, 50, False),
        (200, 150, False),
        (200, 150.5, True),
        (-30, 100, True),  # outside the image
    ],
)
def test_edge_margin(cx: float, cy: float, near: bool) -> None:
    subject = edge_engine()
    step(subject, 0, at(cx, cy))
    assert step(subject, 0.5).ids == [1]
    assert step(subject, 0.75).ids == ([] if near else [1])


@pytest.mark.parametrize(("edge_unseen_s", "max_unseen_s"), [(0.0, 2.0), (2.0, 0.0)])
def test_edge_time_replaces_max_unseen(edge_unseen_s: float, max_unseen_s: float) -> None:
    subject = edge_engine(edge_unseen_s=edge_unseen_s, max_unseen_s=max_unseen_s)
    step(subject, 0, at(10, 100), at(200, 100))
    assert step(subject, 0.25).ids == ([1] if edge_unseen_s else [2])


@pytest.mark.parametrize(("second", "near"), [(110.0, False), (90.0, True)])
def test_edge_rule_uses_the_last_observation(second: float, near: bool) -> None:
    # At t = 2 the predicted centre is on the other side of the 100 px line.
    first = 2 * second - 100
    subject = edge_engine(motion=average(1), stages=one_stage(minimum=0.0))
    step(subject, 0, at(first, 100))
    assert step(subject, 1, at(second, 100)).ids == [1]
    assert step(subject, 2).ids == ([] if near else [1])


def test_no_detections_with_every_new_block() -> None:
    subject = edge_engine(
        motion=MOTION,
        replay_gaps=True,
        strong_per_tenfold=-0.1,
        new_track_per_tenfold=0.1,
        stages=[
            match(STRONG, ALL, BBSI, 0.5, step=0.05, prefer=((0, 0.2, 3.0, 0.0),)),
            match(ANY, ALL, LAST_SEEN, 0.3),
        ],
    )
    assert step(subject, 0).ids == []
    step(subject, 1, at(200, 100))
    out = step(subject, 1.5)
    assert (out.ids, out.states, out.index) == ([1], [2], [-1])


# Camera motion, decision 0004. Numbers checked by hand.

PAN = [[1, 0, -20], [0, 1, 5]]  # the scene moves 20 px left and 5 px down
ZOOM = [[2, 0, 0], [0, 2, 0]]
QUARTER_TURN = [[0, -1, 0], [1, 0, 0]]  # x' = -y, y' = x
SHEAR = [[1, 0.5, 0], [0, 1, 0]]  # column norms 1 and sqrt(1.25), row norms sqrt(1.25) and 1
ERRORS = [
    ([[1, 0, 0]], "shape"),
    ([[1, 0, 0], [0, 1, np.nan]], "finite"),
    ([[1, 0, 0], [0, -1, 0]], "mirror"),
    ([[0, 0, 0], [0, 0, 0]], "mirror"),
    ([[0.001, 0, 0], [0, 1, 0]], "stretch x"),
    ([[1, 0, 0], [0, 150, 0]], "stretch y"),
    ([[1, 0, 2e6], [0, 1, 0]], "tx must"),
    ([[1, 0, 0], [0, 1, -1e6 - 1]], "ty must"),
]


def one_track(box: tuple[float, ...] = (0.0, 0.0, 100.0, 100.0)) -> ReferenceEngine:
    subject = engine(include=LOST)
    subject.update(np.array([[*box, 0.9, 0]], np.float32), 0.0)
    return subject


def test_pan_moves_the_track_and_its_observation() -> None:
    subject = one_track()
    subject.move_camera(checked_camera(PAN))
    (track,) = subject.tracks
    assert track.x.tolist() == [30.0, 55.0, 100.0, 100.0, 0, 0, 0, 0]
    assert track.observations[0].box.tolist() == [-20.0, 5.0, 80.0, 105.0]
    assert track.filter_at_last[0].tolist() == track.x.tolist()


def test_zoom_scales_the_centre_sizes_and_variances() -> None:
    subject = one_track()
    (track,) = subject.tracks
    before = track.p.copy()
    subject.move_camera(checked_camera(ZOOM))
    assert track.x.tolist() == [100.0, 100.0, 200.0, 200.0, 0, 0, 0, 0]
    # Position variances grow with the square of the stretch, velocity ones too.
    assert np.allclose(np.diag(track.p), 4 * np.diag(before))
    assert np.allclose(track.p - np.diag(np.diag(track.p)), 0)


def test_quarter_turn_moves_velocity_and_keeps_sizes() -> None:
    subject = one_track((100.0, 50.0, 140.0, 130.0))  # centre (120, 90), 40 by 80
    (track,) = subject.tracks
    track.x[4:6] = [10.0, 3.0]
    track.p[0, 0], track.p[1, 1] = 100.0, 250.0
    subject.move_camera(checked_camera(QUARTER_TURN))
    assert track.x.tolist() == [-90.0, 120.0, 40.0, 80.0, -3.0, 10.0, 0, 0]
    # The new x variance is the old y one, and the covariance a turn creates is dropped.
    assert (track.p[0, 0], track.p[1, 1]) == (250.0, 100.0)
    assert track.p[0, 1] == track.p[1, 0] == 0.0


def test_width_uses_the_column_of_the_matrix() -> None:
    subject = one_track()
    subject.move_camera(checked_camera(SHEAR))
    (track,) = subject.tracks
    assert track.x[2] == 100.0
    assert track.x[3] == pytest.approx(100 * np.sqrt(1.25))


def test_identity_changes_nothing() -> None:
    plain, identity = one_track(), one_track()
    identity.move_camera(checked_camera([[1, 0, 0], [0, 1, 0]]))
    for left, right in zip(plain.tracks, identity.tracks, strict=True):
        assert np.array_equal(left.x, right.x)
        assert np.array_equal(left.p, right.p)


@pytest.mark.parametrize(("camera", "problem"), ERRORS)
def test_every_camera_error_names_the_camera_and_changes_nothing(
    camera: list[list[float]], problem: str
) -> None:
    subject = one_track()
    before = [t.x.copy() for t in subject.tracks]
    with pytest.raises(ValueError, match=f"camera.*{problem}"):
        subject.update(np.empty((0, 6), np.float32), 0.1, camera)
    assert subject.time == 0.0
    assert subject.kept is None
    assert all(np.array_equal(a, t.x) for a, t in zip(before, subject.tracks, strict=True))


def test_a_skipped_frame_is_kept_and_combined_with_the_next() -> None:
    dets = np.empty((0, 6), np.float32)
    # Times 0, 0 (skipped with PAN), then 0.1 with ZOOM: the same as one frame at 0.1
    # that moves by ZOOM after PAN.
    options = {"skip_bad_time": True}
    skipped = engine(include=LOST, **options)
    once = engine(include=LOST, **options)
    for subject in (skipped, once):
        subject.update(np.array([[0, 0, 100, 100, 0.9, 0]], np.float32), 0.0)
    skipped.update(dets, 0.0, PAN)
    assert skipped.kept is not None
    skipped_out = skipped.update(dets, 0.1, ZOOM)
    combined = checked_camera(ZOOM) @ checked_camera(PAN)
    once_out = once.update(dets, 0.1, combined[:2].tolist())
    assert skipped.kept is None
    assert [t.x.tolist() for t in skipped.tracks] == [t.x.tolist() for t in once.tracks]
    assert skipped_out[0].tolist() == once_out[0].tolist() == [1]


def test_reset_forgets_the_kept_motion() -> None:
    subject = engine(include=LOST, skip_bad_time=True)
    subject.update(np.array([[0, 0, 100, 100, 0.9, 0]], np.float32), 0.0)
    subject.update(np.empty((0, 6), np.float32), 0.0, PAN)
    subject.reset()
    subject.update(np.array([[0, 0, 100, 100, 0.9, 0]], np.float32), 0.0)
    subject.update(np.empty((0, 6), np.float32), 0.1)
    assert subject.tracks[0].x[0] == 50.0
