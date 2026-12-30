"""Per-class overrides and class groups."""

from typing import Any

import numpy as np
import pytest

from tracky import (
    ClassOverride,
    Config,
    Lifecycle,
    Match,
    ScoreLevels,
    Stationary,
    Tracker,
)

ONE_LEVEL = ScoreLevels(strong=0.5, weak=0.5, new_track=0.5)


def det(x: float, score: float, class_id: int) -> list[float]:
    return [x, 0.0, x + 100.0, 100.0, score, class_id]


def frame(*rows: list[float]) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def test_per_class_strong_and_new_track_levels() -> None:
    config = Config(
        stages=[Match()],
        scores=ONE_LEVEL,
        per_class={
            1: ClassOverride(strong_score=0.8, weak_score=0.8, new_track_score=0.95),
            2: ClassOverride(new_track_score=0.9),
        },
    )
    tracker = Tracker(config)
    out = tracker.update(
        dets=frame(det(0, 0.7, 0), det(200, 0.7, 1), det(400, 0.8, 2)),
        timestamp=0.0,
    )
    assert out.ids.tolist() == [1]
    assert out.class_ids.tolist() == [0]
    out = tracker.update(
        dets=frame(det(600, 0.85, 1), det(800, 0.95, 2)),
        timestamp=0.1,
    )
    assert out.class_ids.tolist() == [2]


def test_per_class_confirm_hits_at_start_and_on_match() -> None:
    config = Config(
        stages=[Match(dets="any")],
        scores=ONE_LEVEL,
        per_class={1: ClassOverride(confirm_hits=2)},
    )
    tracker = Tracker(config, include=("tentative",))
    out = tracker.update(dets=frame(det(0, 0.9, 0), det(200, 0.9, 1)), timestamp=0.0)
    assert out.ids.tolist() == [1, 2]
    assert out.states.tolist() == [1, 0]  # confirmed, tentative
    out = tracker.update(dets=frame(det(0, 0.9, 0), det(200, 0.9, 1)), timestamp=0.1)
    assert out.states.tolist() == [1, 1]


def test_per_class_max_unseen_removes_only_that_class() -> None:
    config = Config(
        stages=[Match()],
        scores=ONE_LEVEL,
        lifecycle=Lifecycle(max_unseen_s=1.0),
        per_class={1: ClassOverride(max_unseen_s=0.0)},
    )
    tracker = Tracker(config, include=("lost",))
    tracker.update(dets=frame(det(0, 0.9, 0), det(200, 0.9, 1)), timestamp=0.0)
    out = tracker.update(dets=frame(), timestamp=0.1)
    assert out.ids.tolist() == [1]
    assert out.class_ids.tolist() == [0]


def test_per_class_fade_changes_which_track_wins() -> None:
    config = Config(
        stages=[Match(dets="any")],
        scores=ONE_LEVEL,
        motion=Stationary(),
        lifecycle=Lifecycle(max_unseen_s=20.0, fade_to=0.5),
        same_class=True,
        per_class={1: ClassOverride(fade_s=1.0, fade_to=0.0)},
        class_groups=[[0, 1]],
    )
    tracker = Tracker(config)
    out = tracker.update(
        dets=frame(det(0, 0.9, 1), det(40, 0.9, 0)),
        timestamp=0.0,
    )
    assert out.ids.tolist() == [1, 2]
    out = tracker.update(dets=frame(det(40, 0.9, 0)), timestamp=0.5)
    assert out.ids.tolist() == [2]
    out = tracker.update(dets=frame(det(10, 0.9, 0)), timestamp=1.0)
    # Track 1 (class 1) faded to 0.818 * e^-1 = 0.301, below track 2's 0.538.
    assert out.ids.tolist() == [2]
    assert out.det_index.tolist() == [0]


@pytest.mark.parametrize("overridden", [True, False])
def test_per_class_new_track_max_iou_suppression(overridden: bool) -> None:
    config = Config(
        stages=[Match()],
        scores=ONE_LEVEL,
        motion=Stationary(),
        per_class={1: ClassOverride(new_track_max_iou=0.5)} if overridden else {},
    )
    tracker = Tracker(config)
    tracker.update(dets=frame(det(0, 0.9, 1)), timestamp=0.0)
    out = tracker.update(
        dets=frame(det(0, 0.95, 1), [0.5, 0.0, 100.5, 100.0, 0.8, 1]),
        timestamp=0.1,
    )
    assert out.ids.tolist() == ([1] if overridden else [1, 2])


def test_class_group_updates_class_id_and_switches_overrides() -> None:
    config = Config(
        stages=[Match()],
        scores=ONE_LEVEL,
        lifecycle=Lifecycle(max_unseen_s=10.0),
        same_class=True,
        class_groups=[[1, 2]],
        per_class={2: ClassOverride(max_unseen_s=0.0)},
    )
    tracker = Tracker(config, include=("lost",))
    out = tracker.update(dets=frame(det(0, 0.9, 1)), timestamp=0.0)
    assert out.class_ids.tolist() == [1]
    out = tracker.update(dets=frame(det(0, 0.9, 2)), timestamp=0.1)
    assert out.ids.tolist() == [1]
    assert out.class_ids.tolist() == [2]
    out = tracker.update(dets=frame(), timestamp=0.2)
    assert out.ids.tolist() == []


def test_class_group_without_group_starts_a_new_track() -> None:
    config = Config(
        stages=[Match()],
        scores=ONE_LEVEL,
        lifecycle=Lifecycle(max_unseen_s=10.0),
        same_class=True,
    )
    tracker = Tracker(config, include=("lost",))
    tracker.update(dets=frame(det(0, 0.9, 1)), timestamp=0.0)
    out = tracker.update(dets=frame(det(0, 0.9, 2)), timestamp=0.1)
    assert out.ids.tolist() == [1, 2]  # track 1 lost, track 2 confirmed
    assert out.class_ids.tolist() == [1, 2]


@pytest.mark.parametrize(
    ("groups", "expected"),
    [([], [1, 2]), ([[0, 1]], [1])],
)
def test_class_group_equivalence_for_new_track_suppression(
    groups: list[list[int]], expected: list[int]
) -> None:
    config = Config(
        stages=[Match()],
        scores=ONE_LEVEL,
        motion=Stationary(),
        lifecycle=Lifecycle(new_track_max_iou=0.5),
        same_class=True,
        class_groups=groups,
    )
    tracker = Tracker(config)
    tracker.update(dets=frame(det(0, 0.9, 0)), timestamp=0.0)
    rows: list[Any] = [det(0, 0.95, 0), [0.5, 0.0, 100.5, 100.0, 0.8, 1]]
    out = tracker.update(dets=frame(*rows), timestamp=0.1)
    assert out.ids.tolist() == expected
