"""The rules of the reference engine, one by one."""

# Test helpers pass values of many types through.
# ruff: noqa: ANN401

from typing import Any, NamedTuple

import numpy as np
import pytest

from reference.tracker import ReferenceEngine

IOU = [(0, 0.0)]
STRONG, WEAK, ANY = 1, 2, 3
TENTATIVE, CONFIRMED, LOST, ALL = 1, 2, 4, 7
MOTION = (0.35, 0.75, 0.05, 0.05, 1.0)


def engine(**changes: Any) -> ReferenceEngine:
    settings: dict[str, Any] = {
        "strong": 0.6,
        "weak": 0.1,
        "new_track": 0.6,
        "motion": MOTION,
        "stages": [(STRONG, ALL, IOU, 0.2), (WEAK, ALL, IOU, 0.2)],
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
    names = ("frames", "skipped", "invalid", "ignored", "started", "evicted", "refused")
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
    subject = engine(stages=[(STRONG, ALL, IOU, 0.2)])
    step(subject, 0, box())
    assert step(subject, 0.1, box(score=score)).states == [state]


@pytest.mark.parametrize(("score", "state"), [(0.75, 2), (0.76, 1)])
def test_similarity_limit_is_strict(score: float, state: int) -> None:
    # The boxes are identical, so IoU is 1 and the similarity is the score.
    subject = engine(stages=[(STRONG, ALL, [(0, 0.0), (1, 0.0)], 0.75)])
    step(subject, 0, box())
    assert step(subject, 0.1, box(score=score)).states[0] == state


def test_buffer_and_score_terms() -> None:
    apart = box(110)
    for stages, ids in [
        ([(STRONG, ALL, IOU, 0.0)], [1, 2]),
        ([(STRONG, ALL, [(0, 0.5)], 0.0)], [1]),
        ([(STRONG, ALL, [(0, 0.5), (1, 0.0)], 0.99)], [1, 2]),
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
    subject = engine(stages=[(ANY, CONFIRMED, IOU, 0.2)])
    step(subject, 0, box())
    assert step(subject, 0.1, box(score=0.5)).states == [1]
    step(subject, 0.2)
    out = step(subject, 0.3, box())  # the lost track is not offered to the stage
    assert (out.ids, out.states) == ([1, 2], [2, 1])


def test_states_are_those_of_the_start_of_the_frame() -> None:
    # A track that the first stage misses stays confirmed for the second.
    subject = engine(stages=[(STRONG, ALL, IOU, 0.2), (WEAK, CONFIRMED, IOU, 0.2)])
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
