"""Debug tracing: matches, misses, removals and ID-switch root causes."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator

import numpy as np
import pytest

import tracky
from tracky import Tracker
from tracky.cache import CacheWriter, SequenceCache
from tracky.debug import (
    FrameTrace,
    IdSwitch,
    MatchEvent,
    MissEvent,
    RemoveEvent,
    Trace,
    trace,
)
from tracky.eval import evaluate


def frame(*rows: list[float]) -> np.ndarray:
    return np.asarray(rows, dtype=np.float32).reshape(-1, 6)


def oriented_frame(*rows: list[float]) -> np.ndarray:
    return np.asarray(rows, dtype=np.float32).reshape(-1, 7)


def truth(
    *pairs: tuple[list[int], list[list[float]]], coords: int = 4
) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        (
            np.asarray(ids, dtype=np.int64),
            np.asarray(boxes, dtype=np.float64).reshape(-1, coords),
        )
        for ids, boxes in pairs
    ]


def make_two_switch_cache(*, timestamps: bool = False, fps: float = 30.0) -> SequenceCache:
    writer = CacheWriter(fps=None if timestamps else fps)
    a = [0.0, 0.0, 20.0, 20.0]
    b = [100.0, 100.0, 120.0, 120.0]
    for index in range(14):
        rows: list[list[float]] = []
        gt_ids: list[int] = []
        gt_boxes: list[list[float]] = []
        if index not in (2, 3, 4):
            rows.append([*a, 0.9, 0.0])
            gt_ids.append(1)
            gt_boxes.append(a)
        if index not in (8, 9, 10):
            rows.append([*b, 0.9, 0.0])
            gt_ids.append(2)
            gt_boxes.append(b)
        writer.append(
            np.asarray(rows, dtype=np.float32).reshape(-1, 6),
            timestamp=index / fps if timestamps else None,
            gt_ids=np.asarray(gt_ids, dtype=np.int64),
            gt_boxes=np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4),
        )
    return writer.build()


def test_module_exports_and_event_types() -> None:
    assert tracky.debug.trace is trace
    assert "debug" in tracky.__all__
    assert set(tracky.debug.__all__) == {
        "FrameTrace",
        "IdSwitch",
        "MatchEvent",
        "MissEvent",
        "RemoveEvent",
        "Trace",
        "trace",
    }
    expected = {
        MatchEvent: [
            "frame",
            "track_id",
            "det_index",
            "score",
            "class_id",
            "prev_state",
            "new_state",
            "was_recovery",
        ],
        MissEvent: ["frame", "track_id", "prev_state", "unseen_s", "reason"],
        RemoveEvent: ["frame", "track_id", "last_state", "last_unseen_s", "reason"],
        IdSwitch: [
            "frame",
            "gt_id",
            "old_track_id",
            "new_track_id",
            "reason",
            "gap_frames",
            "old_track_state",
            "new_track_state",
            "old_iou",
            "new_iou",
            "det_score",
        ],
        FrameTrace: ["frame", "timestamp", "matches", "misses", "removals", "switches"],
        Trace: [
            "frames",
            "switches",
            "total_matches",
            "total_misses",
            "total_starts",
            "total_recoveries",
            "total_removals",
        ],
    }
    for cls, names in expected.items():
        assert dataclasses.is_dataclass(cls)
        assert [field.name for field in dataclasses.fields(cls)] == names
    event = MatchEvent(0, 1, 0, 0.9, 0, None, "confirmed", False)
    assert not hasattr(event, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.score = 0.5


def test_clean_single_object_tracking() -> None:
    box = [10.0, 20.0, 50.0, 80.0, 0.9, 0.0]
    frames = [frame(box) for _ in range(5)]
    result = trace("bytetrack", frames, fps=30, confirm_hits=1)
    assert result.total_matches == 5
    assert result.total_starts == 1
    assert result.total_misses == 0
    assert result.total_recoveries == 0
    assert result.total_removals == 0
    assert result.switches == ()
    assert len(result.frames) == 5
    for index, frame_trace in enumerate(result.frames):
        assert frame_trace.frame == index
        assert frame_trace.timestamp == pytest.approx(index / 30)
        assert len(frame_trace.matches) == 1
        assert frame_trace.misses == ()
        assert frame_trace.removals == ()
        assert frame_trace.switches == ()
        event = frame_trace.matches[0]
        assert event.frame == index
        assert event.track_id == 1
        assert event.det_index == 0
        assert event.score == pytest.approx(0.9)
        assert event.class_id == 0
        assert event.prev_state == (None if index == 0 else "confirmed")
        assert event.new_state == "confirmed"
        assert event.was_recovery is False


def test_miss_recovery_and_unseen_timeout_removal() -> None:
    box = [0.0, 0.0, 20.0, 20.0, 0.9, 0.0]
    frames = [
        frame(box),
        frame(box),
        frame(),
        frame(box),
        frame(),
        frame(),
        frame(),
        frame(),
    ]
    result = trace("bytetrack", frames, fps=30, max_unseen_s=0.05)
    assert result.total_matches == 3
    assert result.total_misses == 2
    assert result.total_starts == 1
    assert result.total_recoveries == 1
    assert result.total_removals == 1
    assert result.switches == ()

    miss = result.frames[2].misses[0]
    assert miss.frame == 2
    assert miss.track_id == 1
    assert miss.prev_state == "confirmed"
    assert miss.reason == "no_detections"
    assert miss.unseen_s == pytest.approx(1 / 30)

    recovery = result.frames[3].matches[0]
    assert recovery.track_id == 1
    assert recovery.prev_state == "lost"
    assert recovery.new_state == "confirmed"
    assert recovery.was_recovery is True

    assert [event.reason for event in result.frames[4].misses] == ["no_detections"]
    assert result.frames[5].misses == ()
    removal = result.frames[5].removals[0]
    assert removal.frame == 5
    assert removal.track_id == 1
    assert removal.last_state == "lost"
    assert removal.last_unseen_s == pytest.approx(1 / 30)
    assert removal.reason == "unseen_timeout"
    assert result.frames[6].matches == ()
    assert result.frames[6].misses == ()
    assert result.frames[6].removals == ()
    assert result.frames[7].removals == ()


def test_miss_reasons_classify_overlap_and_class() -> None:
    box = [0.0, 0.0, 20.0, 20.0, 0.9, 0.0]
    other_class = [0.0, 0.0, 20.0, 20.0, 0.9, 1.0]
    far = [200.0, 200.0, 220.0, 220.0, 0.9, 0.0]
    frames = [frame(box), frame(box), frame(), frame(other_class), frame(far)]
    result = trace("bytetrack", frames, fps=30, max_unseen_s=1.0, confirm_hits=1)

    assert result.frames[2].misses[0].reason == "no_detections"
    class_miss = result.frames[3].misses[0]
    assert class_miss.track_id == 1
    assert class_miss.prev_state == "lost"
    assert class_miss.reason == "class_mismatch"
    far_misses = {event.track_id: event for event in result.frames[4].misses}
    assert far_misses[1].reason == "below_min_similarity_or_unmatched"
    assert far_misses[2].reason == "below_min_similarity_or_unmatched"


def test_switch_track_removed_before_reappear() -> None:
    box = [0.0, 0.0, 20.0, 20.0, 0.9, 0.0]
    gt_box = [0.0, 0.0, 20.0, 20.0]
    frames = [
        frame(box),
        frame(box),
        frame(),
        frame(),
        frame(),
        frame(),
        frame(box),
        frame(box),
    ]
    gt = truth(
        ([1], [gt_box]),
        ([1], [gt_box]),
        ([], []),
        ([], []),
        ([], []),
        ([], []),
        ([1], [gt_box]),
        ([1], [gt_box]),
    )
    result = trace("bytetrack", frames, ground_truth=gt, fps=30, max_unseen_s=0.05)
    assert len(result.switches) == 1
    switch = result.switches[0]
    assert switch.frame == 6
    assert switch.gt_id == 1
    assert switch.old_track_id == 1
    assert switch.new_track_id == 2
    assert switch.reason == "track_removed_before_reappear"
    assert switch.gap_frames == 4
    assert switch.old_track_state == "removed"
    assert switch.new_track_state == "started"
    assert switch.old_iou == pytest.approx(1.0)
    assert switch.new_iou == pytest.approx(1.0)
    assert switch.det_score == pytest.approx(0.9)
    removal_frames = [item.frame for item in result.frames if item.removals]
    assert removal_frames == [3]
    assert result.frames[3].removals[0].reason == "unseen_timeout"
    assert result.frames[6].switches == (switch,)
    assert result.switches_by_reason() == {"track_removed_before_reappear": 1}


def test_switch_stolen_by_lost_track() -> None:
    a = [0.0, 0.0, 20.0, 20.0, 0.9, 0.0]
    b = [100.0, 0.0, 120.0, 20.0, 0.9, 0.0]
    frames = [frame(a, b), frame(a), frame(b)]
    gt = truth(
        ([1, 2], [[0.0, 0.0, 20.0, 20.0], [100.0, 0.0, 120.0, 20.0]]),
        ([1], [[0.0, 0.0, 20.0, 20.0]]),
        ([1], [[100.0, 0.0, 120.0, 20.0]]),
    )
    result = trace("bytetrack", frames, ground_truth=gt, fps=30, max_unseen_s=1.0, confirm_hits=1)
    assert result.frames[1].misses[0].track_id == 2
    assert result.frames[1].misses[0].reason == "below_min_similarity_or_unmatched"
    recovery = result.frames[2].matches[0]
    assert recovery.track_id == 2
    assert recovery.prev_state == "lost"
    assert recovery.was_recovery is True
    assert len(result.switches) == 1
    switch = result.switches[0]
    assert switch.frame == 2
    assert switch.gt_id == 1
    assert switch.old_track_id == 1
    assert switch.new_track_id == 2
    assert switch.reason == "stolen_by_lost_track"
    assert switch.gap_frames == 0
    assert switch.old_track_state == "confirmed"
    assert switch.new_track_state == "lost"
    assert switch.old_iou == pytest.approx(0.0)
    assert switch.new_iou == pytest.approx(1.0)
    assert switch.det_score == pytest.approx(0.9)
    assert result.switches_by_reason() == {"stolen_by_lost_track": 1}


def test_switch_stolen_by_active_track() -> None:
    a = [0.0, 0.0, 20.0, 20.0, 0.9, 0.0]
    b = [100.0, 0.0, 120.0, 20.0, 0.9, 0.0]
    frames = [frame(a, b), frame(b)]
    gt = truth(
        ([1, 2], [[0.0, 0.0, 20.0, 20.0], [100.0, 0.0, 120.0, 20.0]]),
        ([1], [[100.0, 0.0, 120.0, 20.0]]),
    )
    result = trace("bytetrack", frames, ground_truth=gt, fps=30, max_unseen_s=1.0, confirm_hits=1)
    assert len(result.switches) == 1
    switch = result.switches[0]
    assert switch.frame == 1
    assert switch.gt_id == 1
    assert switch.old_track_id == 1
    assert switch.new_track_id == 2
    assert switch.reason == "stolen_by_active_track"
    assert switch.gap_frames == 0
    assert switch.old_track_state == "confirmed"
    assert switch.new_track_state == "confirmed"
    assert switch.old_iou == pytest.approx(0.0)
    assert switch.new_iou == pytest.approx(1.0)
    assert switch.det_score == pytest.approx(0.9)
    assert result.switches_by_reason() == {"stolen_by_active_track": 1}


def test_switch_missed_and_new_track() -> None:
    a = [0.0, 0.0, 20.0, 20.0, 0.9, 0.0]
    far = [200.0, 200.0, 220.0, 220.0, 0.9, 0.0]
    frames = [frame(a), frame(far)]
    gt = truth(
        ([1], [[0.0, 0.0, 20.0, 20.0]]),
        ([1], [[200.0, 200.0, 220.0, 220.0]]),
    )
    result = trace("bytetrack", frames, ground_truth=gt, fps=30, max_unseen_s=1.0, confirm_hits=1)
    assert result.frames[0].matches[0].prev_state is None
    assert result.frames[1].matches[0].prev_state is None
    assert [event.track_id for event in result.frames[1].misses] == [1]
    assert len(result.switches) == 1
    switch = result.switches[0]
    assert switch.frame == 1
    assert switch.gt_id == 1
    assert switch.old_track_id == 1
    assert switch.new_track_id == 2
    assert switch.reason == "missed_and_new_track"
    assert switch.gap_frames == 0
    assert switch.old_track_state == "confirmed"
    assert switch.new_track_state == "started"
    assert switch.old_iou == pytest.approx(0.0)
    assert switch.new_iou == pytest.approx(1.0)
    assert switch.det_score == pytest.approx(0.9)
    assert result.switches_by_reason() == {"missed_and_new_track": 1}


def test_tentative_and_evicted_removal_reasons() -> None:
    a = [0.0, 0.0, 20.0, 20.0, 0.9, 0.0]
    far = [200.0, 200.0, 220.0, 220.0, 0.9, 0.0]

    tentative_config = tracky.Config(
        stages=[tracky.Match(dets="any", min_similarity=0.2)],
        scores=tracky.ScoreLevels(strong=0.6, weak=0.6),
        lifecycle=tracky.Lifecycle(confirm_hits=2, max_unseen_s=1.0),
    )
    tentative = trace(tentative_config, [frame(a), frame()], fps=30)
    assert tentative.frames[0].matches[0].new_state == "tentative"
    assert tentative.frames[1].removals[0].last_state == "tentative"
    assert tentative.frames[1].removals[0].reason == "tentative_missed"

    eviction_config = tracky.Config(
        stages=[tracky.Match(dets="any", min_similarity=0.2)],
        scores=tracky.ScoreLevels(strong=0.6, weak=0.6),
        lifecycle=tracky.Lifecycle(confirm_hits=1, max_unseen_s=1.0, max_tracks=1),
    )
    evicted = trace(eviction_config, [frame(a), frame(), frame(far)], fps=30)
    removal = evicted.frames[2].removals[0]
    assert removal.track_id == 1
    assert removal.last_state == "lost"
    assert removal.reason == "evicted_or_removed"


def test_switch_tentative_removed() -> None:
    a = [0.0, 0.0, 20.0, 20.0, 0.9, 0.0]
    b = [100.0, 100.0, 120.0, 120.0, 0.9, 0.0]
    frames = [frame(a), frame(b)]
    gt = truth(
        ([1], [[0.0, 0.0, 20.0, 20.0]]),
        ([1], [[100.0, 100.0, 120.0, 120.0]]),
    )
    result = trace("bytetrack", frames, ground_truth=gt, fps=30, confirm_hits=2)
    assert result.frames[0].matches[0].new_state == "tentative"
    assert result.frames[1].removals[0].track_id == 1
    assert result.frames[1].removals[0].reason == "tentative_missed"
    assert len(result.switches) == 1
    switch = result.switches[0]
    assert switch.frame == 1
    assert switch.gt_id == 1
    assert switch.old_track_id == 1
    assert switch.new_track_id == 2
    assert switch.reason == "tentative_removed"
    assert switch.old_track_state == "tentative"
    assert switch.new_track_state == "started"
    assert result.switches_by_reason() == {"tentative_removed": 1}


def test_sequence_cache_uses_timestamps_and_ground_truth_automatically() -> None:
    writer = CacheWriter()
    box = [0.0, 0.0, 20.0, 20.0]
    timestamps = [index / 30 for index in range(7)]
    for index in range(7):
        present = index not in (2, 3, 4)
        rows = [[*box, 0.9, 0.0]] if present else []
        gt_ids = [1] if present else []
        gt_boxes = [box] if present else []
        writer.append(
            np.asarray(rows, dtype=np.float32).reshape(-1, 6),
            timestamp=timestamps[index],
            gt_ids=np.asarray(gt_ids, dtype=np.int64),
            gt_boxes=np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4),
        )
    cache = writer.build()
    result = trace("bytetrack", cache, max_unseen_s=0.05)
    assert [item.timestamp for item in result.frames] == pytest.approx(timestamps)
    assert len(result.switches) == 1
    switch = result.switches[0]
    assert switch.frame == 5
    assert switch.reason == "track_removed_before_reappear"
    assert result.switches_by_reason() == {"track_removed_before_reappear": 1}
    assert result.total_matches == 4
    assert result.total_removals == 1


def test_sequence_cache_replays_camera_and_embeddings() -> None:
    writer = CacheWriter(fps=30)
    box = [10.0, 10.0, 40.0, 50.0]
    camera = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    embeddings = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    for _ in range(3):
        writer.append(
            np.asarray([[*box, 0.9, 0.0]], dtype=np.float32),
            camera=camera,
            embeddings=embeddings,
            gt_ids=np.asarray([1], dtype=np.int64),
            gt_boxes=np.asarray([box], dtype=np.float32).reshape(-1, 4),
        )
    cache = writer.build()
    result = trace("botsort", cache, appearance=True)
    assert result.total_matches == 3
    assert result.total_starts == 1
    assert result.switches == ()


def test_oriented_boxes() -> None:
    writer = CacheWriter(fps=30, geometry="oriented")
    first = [60.0, 60.0, 40.0, 24.0, 0.25]
    second = [300.0, 300.0, 40.0, 24.0, 0.25]
    for box in (first, first, second, second):
        writer.append(
            np.asarray([[*box, 0.9, 0.0]], dtype=np.float32),
            gt_ids=np.asarray([1], dtype=np.int64),
            gt_boxes=np.asarray([box], dtype=np.float32).reshape(-1, 5),
        )
    cache = writer.build()
    result = trace("bytetrack", cache, geometry="oriented")
    assert result.total_matches == 4
    assert result.total_starts == 2
    assert result.total_misses == 2
    assert len(result.switches) == 1
    switch = result.switches[0]
    assert switch.frame == 2
    assert switch.gt_id == 1
    assert switch.old_track_id == 1
    assert switch.new_track_id == 2
    assert switch.reason == "missed_and_new_track"
    assert switch.gap_frames == 0
    assert switch.old_track_state == "confirmed"
    assert switch.new_track_state == "started"
    assert switch.old_iou == pytest.approx(0.0)
    assert switch.new_iou == pytest.approx(1.0)
    assert switch.det_score == pytest.approx(0.9)


def test_summary_reasons_and_json_round_trip() -> None:
    cache = make_two_switch_cache()
    result = trace("bytetrack", cache, fps=30, max_unseen_s=0.05)
    assert len(result.switches) == 2
    assert result.switches_by_reason() == {"track_removed_before_reappear": 2}
    assert [switch.frame for switch in result.switches] == [5, 11]

    summary = result.summary()
    assert f"total_matches: {result.total_matches}" in summary
    assert f"total_misses: {result.total_misses}" in summary
    assert f"total_starts: {result.total_starts}" in summary
    assert f"total_recoveries: {result.total_recoveries}" in summary
    assert f"total_removals: {result.total_removals}" in summary
    assert "total_switches: 2" in summary
    assert "track_removed_before_reappear: 2" in summary
    assert "frame 5:" in summary
    assert "frame 11:" in summary

    short = result.summary(max_switches=1)
    assert "frame 5:" in short
    assert "frame 11:" not in short
    assert "... and 1 more" in short

    data = result.to_dict()
    assert set(data) == {
        "frames",
        "switches",
        "total_matches",
        "total_misses",
        "total_starts",
        "total_recoveries",
        "total_removals",
        "switches_by_reason",
        "summary",
    }
    assert data["total_matches"] == result.total_matches
    assert data["switches_by_reason"] == {"track_removed_before_reappear": 2}
    assert len(data["frames"]) == len(cache)
    first_match = data["frames"][0]["matches"][0]
    assert set(first_match) == {
        "frame",
        "track_id",
        "det_index",
        "score",
        "class_id",
        "prev_state",
        "new_state",
        "was_recovery",
    }
    assert first_match["track_id"] == 1
    assert first_match["prev_state"] is None
    assert data["frames"][0]["timestamp"] == pytest.approx(0.0)
    first_switch = data["switches"][0]
    assert set(first_switch) == {
        "frame",
        "gt_id",
        "old_track_id",
        "new_track_id",
        "reason",
        "gap_frames",
        "old_track_state",
        "new_track_state",
        "old_iou",
        "new_iou",
        "det_score",
    }
    assert first_switch["reason"] == "track_removed_before_reappear"
    assert json.loads(result.to_json()) == data
    assert result.to_json() == json.dumps(data, allow_nan=False)


def test_switch_count_matches_evaluate_idsw() -> None:
    cache = make_two_switch_cache(timestamps=True)
    result = trace("bytetrack", cache, max_unseen_s=0.05)
    assert len(result.switches) == 2
    tracker = Tracker("bytetrack", max_unseen_s=0.05)
    predictions = cache.replay(tracker)
    expected = evaluate(cache.ground_truth(), predictions)
    assert expected.idsw >= 2
    assert len(result.switches) == expected.idsw
    assert result.switches_by_reason() == {"track_removed_before_reappear": 2}


def test_trace_snapshots_reused_frame_buffers() -> None:
    def frames() -> Iterator[np.ndarray]:
        row = frame([0.0, 0.0, 10.0, 10.0, 0.9, 0.0])
        for x in (0.0, 100.0):
            row[:, [0, 2]] = x, x + 10.0
            yield row

    result = trace("sort", frames(), fps=30, confirm_hits=1)
    assert result.total_starts == 2
    assert [item.frame for item in result.frames] == [0, 1]


def test_plain_sequence_without_fps_and_input_checks() -> None:
    box = [0.0, 0.0, 20.0, 20.0, 0.9, 0.0]
    result = trace("bytetrack", [frame(box), frame(box), frame(box)])
    assert [item.timestamp for item in result.frames] == [0.0, 1.0, 2.0]
    assert result.total_matches == 3
    with pytest.raises(ValueError, match="iou_threshold"):
        trace("bytetrack", [frame(box)], iou_threshold=1.5)
    with pytest.raises(ValueError, match="ground_truth"):
        trace(
            "bytetrack",
            [frame(box), frame(box)],
            ground_truth=truth(([1], [[0.0, 0.0, 20.0, 20.0]])),
            fps=30,
        )
    with pytest.raises(ValueError, match="sequence"):
        trace("bytetrack", "not frames")
