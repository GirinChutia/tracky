"""TrackTrack's preset and Track-Aware Initialization behave as described."""

from dataclasses import replace

import numpy as np

from tracky import Stationary, Tracker, presets


def dets(*rows: list[float]) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def test_tracktrack_confirms_a_track_after_two_hits() -> None:
    tracker = Tracker("tracktrack")
    row = dets([0.0, 0.0, 10.0, 10.0, 0.9, 0.0])
    assert tracker.update(row, timestamp=0.0).ids.tolist() == []
    assert tracker.update(row, timestamp=0.1).ids.tolist() == [1]


def test_tracktrack_suppresses_overlapping_new_detections_by_score() -> None:
    low = [0.5, 0.0, 10.5, 10.0, 0.8, 0.0]
    high = [0.0, 0.0, 10.0, 10.0, 0.95, 0.0]
    aware = Tracker("tracktrack", confirm_hits=1)
    out = aware.update(dets(low, high), timestamp=0.0)
    assert out.ids.tolist() == [1]
    assert out.det_index.tolist() == [1]
    # With suppression off both start.
    plain = Tracker("tracktrack", confirm_hits=1, new_track_max_iou=1.0)
    out = plain.update(dets(low, high), timestamp=0.0)
    assert out.ids.tolist() == [1, 2]
    assert out.det_index.tolist() == [0, 1]


def test_tracktrack_ties_break_by_ascending_detection_index() -> None:
    first = [0.0, 0.0, 10.0, 10.0, 0.9, 0.0]
    second = [0.5, 0.0, 10.5, 10.0, 0.9, 0.0]
    out = Tracker("tracktrack", confirm_hits=1).update(dets(first, second), timestamp=0.0)
    assert out.ids.tolist() == [1]
    assert out.det_index.tolist() == [0]


def test_tracktrack_suppresses_new_detection_overlapping_active_track() -> None:
    first = dets([0.0, 0.0, 10.0, 10.0, 0.95, 0.0])
    second = dets([0.0, 0.0, 10.0, 10.0, 0.95, 0.0], [0.5, 0.0, 10.5, 10.0, 0.8, 0.0])
    aware = Tracker("tracktrack", confirm_hits=1)
    assert aware.update(first, timestamp=0.0).ids.tolist() == [1]
    out = aware.update(second, timestamp=0.1)
    assert out.ids.tolist() == [1]
    assert out.det_index.tolist() == [0]

    plain = Tracker("tracktrack", confirm_hits=1, new_track_max_iou=1.0)
    assert plain.update(first, timestamp=0.0).ids.tolist() == [1]
    assert plain.update(second, timestamp=0.1).ids.tolist() == [1, 2]


def test_tracktrack_same_class_limits_which_tracks_suppress() -> None:
    first = dets([0.0, 0.0, 10.0, 10.0, 0.95, 0.0])
    second = dets([0.0, 0.0, 10.0, 10.0, 0.95, 0.0], [0.5, 0.0, 10.5, 10.0, 0.8, 1.0])
    for same_class, expected in [(True, [1, 2]), (False, [1])]:
        tracker = Tracker("tracktrack", confirm_hits=1, same_class=same_class)
        assert tracker.update(first, timestamp=0.0).ids.tolist() == [1]
        assert tracker.update(second, timestamp=0.1).ids.tolist() == expected


def test_tracktrack_lost_tracks_do_not_suppress_new_tracks() -> None:
    tracker = Tracker(
        "tracktrack", confirm_hits=1, min_iou=0.9, new_track_max_iou=0.2, include=("lost",)
    )
    first = dets([0.0, 0.0, 10.0, 10.0, 0.95, 0.0])
    assert tracker.update(first, timestamp=0.0).ids.tolist() == [1]
    out = tracker.update(dets([5.0, 0.0, 15.0, 10.0, 0.9, 0.0]), timestamp=0.1)
    assert out.ids.tolist() == [1, 2]
    assert out.states.tolist() == [2, 1]


def test_tracktrack_track_aware_initialization_checks_the_post_update_box() -> None:
    config = replace(presets.tracktrack(confirm_hits=1), motion=Stationary())
    tracker = Tracker(config)
    first = dets([0.0, 0.0, 10.0, 10.0, 0.9, 0.0])
    assert tracker.update(first, timestamp=0.0).ids.tolist() == [1]
    # Track 1 (predicted [0, 10]) matches [5, 15] with IoU 1/3. The corrected box is
    # [5, 15]; the leftover [8, 18] overlaps it by 0.538, above 0.5, while its overlap
    # with the predicted box is only 0.111.
    second = dets([5.0, 0.0, 15.0, 10.0, 0.9, 0.0], [8.0, 0.0, 18.0, 10.0, 0.8, 0.0])
    out = tracker.update(second, timestamp=0.1)
    assert out.ids.tolist() == [1]
    assert out.det_index.tolist() == [0]


def test_tracktrack_with_appearance_needs_embeddings() -> None:
    tracker = Tracker("tracktrack", appearance=True)
    row = dets([0.0, 0.0, 10.0, 10.0, 0.9, 0.0])
    tracker.update(row, timestamp=0.0, embeddings=np.array([[1.0, 0.0]], dtype=np.float32))
    with np.testing.assert_raises_regex(ValueError, "embeddings must be given"):
        tracker.update(row, timestamp=0.1)
