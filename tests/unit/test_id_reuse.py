"""An object must not take the ID of another one: gaps, fixed cameras and weak pairs."""

from typing import Any

import numpy as np
import pytest

from reference.tracker import ReferenceEngine
from tracky import Tracker, presets
from tracky.tracker import _engine_arguments

NO_DETS = np.zeros((0, 6), np.float32)


def box(x: float, y: float = 200.0, w: float = 50.0, h: float = 100.0) -> list[float]:
    """A detection with its centre at ``(x, y)``."""
    return [x - w / 2, y - h / 2, x + w / 2, y + h / 2, 0.9, 0.0]


def dets(*rows: list[float]) -> np.ndarray:
    return np.array(rows, np.float32).reshape(-1, 6)


def last_id(tracker: Tracker, start: float, step: float = 1 / 30, frames: int = 5) -> int:
    """The ID of one still object over ``frames`` frames from ``start``."""
    for k in range(frames):
        out = tracker.update(dets(box(500)), start + k * step)
    (found,) = out.ids.tolist()
    return int(found)


@pytest.mark.parametrize("preset", ["sort", "bytetrack", "ocsort", "tracky"])
@pytest.mark.parametrize("lost_first", [False, True])
def test_a_long_gap_ends_a_track_with_or_without_empty_frames(
    preset: str, lost_first: bool
) -> None:
    for empty_frames in (0, 120):
        tracker = Tracker(preset)
        assert last_id(tracker, 0.0) == 1
        if lost_first:
            tracker.update(NO_DETS, 5 / 30)
        for k in range(empty_frames):
            tracker.update(NO_DETS, (6 + k) / 30)
        assert last_id(tracker, 3600.0) == 2, empty_frames


def test_a_short_gap_keeps_the_track() -> None:
    tracker = Tracker("bytetrack")
    last_id(tracker, 0.0)
    assert last_id(tracker, 0.9) == 1


@pytest.mark.parametrize("preset", ["sort", "bytetrack", "tracky"])
def test_a_slow_stream_keeps_its_tracks(preset: str) -> None:
    # Each step is longer than every limit, but it is the pace of this stream.
    assert last_id(Tracker(preset), 0.0, step=5.0, frames=10) == 1


def test_a_slow_stream_still_recovers_a_lost_track() -> None:
    # One missed frame at 1 fps: the track is 1 s old at the miss, which is within its 1 s.
    tracker = Tracker("bytetrack")
    last_id(tracker, 0.0, step=1.0, frames=4)
    tracker.update(NO_DETS, 4.0)
    assert last_id(tracker, 5.0, step=1.0) == 1


@pytest.mark.parametrize("preset", ["bytetrack", "ocsort", "sfsort", "tracky"])
def test_the_reference_agrees_over_random_gaps(preset: str) -> None:
    size = (1000.0, 1000.0)
    config = getattr(presets, preset)()
    args: dict[str, Any] = _engine_arguments(
        config, ("lost",), "raise", "raise", image_size=size, meta=b""
    )
    args.pop("meta")
    args["geometry"] = "axis_aligned"
    for seed in range(20):
        rng = np.random.default_rng(seed)
        tracker = Tracker(config, include=("lost",), image_size=size)
        reference = ReferenceEngine(**args)
        time = 0.0
        for frame in range(80):
            seen = rng.random(4) < 0.7
            rows = dets(*(box(100 + 250 * k + rng.normal(0, 2)) for k in range(4) if seen[k]))
            got = tracker.update(rows, time)
            want = reference.update(rows, time)
            assert got.ids.tolist() == want[0].tolist(), (seed, frame)
            assert got.states.tolist() == want[5].tolist(), (seed, frame)
            time += float(rng.choice([1 / 30, 1 / 30, 1 / 30, 0.1, 0.5, 1.2, 3.0, 9.0]))


@pytest.mark.parametrize("camera", [None, np.eye(2, 3)])
def test_people_walking_the_same_way_are_not_a_camera_pan(camera: np.ndarray | None) -> None:
    tracker = Tracker("tracky", image_size=(1920, 1080))
    leaving: set[int] = set()
    entering: set[int] = set()
    for frame in range(240):
        time = frame / 30
        rows = [box(150 * (k + 1) + 150 * time, 200 + 200 * k, 60, 150) for k in range(3)]
        out_x = 1500 + 150 * time
        if out_x < 1900:
            rows.append(box(out_x, 900, 60, 150))
        elif time > 5.5:
            rows.append(box(1890 - 150 * (time - 5.5), 900, 60, 150))
        out = tracker.update(dets(*rows), time, camera=camera)
        found = out.ids[out.det_index == 3].tolist()
        (leaving if time < 5.5 else entering).update(found)
    assert len(leaving) == len(entering) == 1
    assert leaving != entering


@pytest.mark.parametrize("preset", ["ocsort", "deepocsort", "hybridsort", "boosttrack"])
def test_two_weak_pairs_do_not_beat_a_strong_one(preset: str) -> None:
    # Detection 0 is almost on track 1. Giving it to track 2 instead would match both
    # tracks, each with a small overlap. All looks and scores are the same.
    tracker = Tracker(preset)
    extra: dict[str, Any] = {}
    if preset == "deepocsort":
        extra["embeddings"] = np.tile(np.eye(1, 8, dtype=np.float32), (2, 1))
    for frame in range(6):
        out = tracker.update(dets(box(200, w=100), box(253.4, w=100)), frame / 30, **extra)
    assert out.ids.tolist() == [1, 2]
    out = tracker.update(dets(box(205.3, w=100), box(151.8, w=100)), 6 / 30, **extra)
    assert out.ids[out.det_index == 0].tolist() == [1]


def test_looks_still_decide_between_similar_overlaps() -> None:
    # Two objects cross: the boxes alone are ambiguous, the looks are not.
    tracker = Tracker("deepocsort")
    looks = np.eye(2, 8, dtype=np.float32)
    for frame in range(6):
        tracker.update(dets(box(200, w=100), box(240, w=100)), frame / 30, embeddings=looks)
    out = tracker.update(dets(box(218, w=100), box(222, w=100)), 6 / 30, embeddings=looks[::-1])
    assert out.ids[np.argsort(out.det_index)].tolist() == [2, 1]


def turned(scale: float, angle: float) -> np.ndarray:
    """A zoom and roll about the centre of a 1920x1080 image."""
    linear = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    middle = np.array([960.0, 540.0])
    return np.column_stack([linear, middle - linear @ middle])


@pytest.mark.parametrize(
    ("matrix", "kept"),
    [
        (turned(1.003, 0.0), False),
        (turned(1.0, 0.003), False),
        (np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 0.0]]), True),
    ],
    ids=["zoom", "roll", "pan"],
)
def test_only_a_pan_keeps_a_track_lost_at_the_border(matrix: np.ndarray, kept: bool) -> None:
    tracker = Tracker("tracky", image_size=(1920, 1080), include=("lost",))
    for frame in range(150):
        rows = [box(960, 540, 60, 150)]
        if frame < 60:
            rows.append(box(1895, 540, 60, 150))
        out = tracker.update(dets(*rows), frame / 30, camera=matrix)
    # Unseen for 3 s, twice the 1.5 s of an ordinary lost track.
    assert (2 in out.ids.tolist()) is kept
