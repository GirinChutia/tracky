"""Hybrid-SORT's preset and its new blocks behave as described by the paper."""

import numpy as np

from tracky import Tracker, presets


def dets(*rows: list[float]) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def test_hybridsort_vertical_gate_blocks_a_match_ocsort_makes() -> None:
    # Both boxes are 10 high and shifted by 5: IoU = 1/3 and HeightOverlap = 1/3,
    # so the product is 1/9, below min_iou 0.3. OC-SORT matches on IoU 1/3 > 0.3.
    first = dets([0.0, 0.0, 10.0, 10.0, 0.9, 0.0])
    shifted = dets([0.0, 5.0, 10.0, 15.0, 0.9, 0.0])
    hybrid = Tracker("hybridsort", confirm_hits=1, rescue_buffer=0)
    assert hybrid.update(first, timestamp=0.0).ids.tolist() == [1]
    assert hybrid.update(shifted, timestamp=0.1).ids.tolist() == [2]

    ocsort = Tracker("ocsort", confirm_hits=1)
    assert ocsort.update(first, timestamp=0.0).ids.tolist() == [1]
    assert ocsort.update(shifted, timestamp=0.1).ids.tolist() == [1]

    # The default rescue stage catches the box that the vertical gate rejects.
    rescued = Tracker("hybridsort", confirm_hits=1)
    assert rescued.update(first, timestamp=0.0).ids.tolist() == [1]
    assert rescued.update(shifted, timestamp=0.1).ids.tolist() == [1]


def test_confidence_prefers_the_detection_with_the_matching_score() -> None:
    # Track 1 (score 0.9) is at x = 0..10, track 2 (score 0.7) at x = 2..12. The
    # detection at x = 1.5..11.5 (score 0.9) overlaps track 2 more, so without the
    # confidence cue track 2 wins. With weight 1, track 1 gains 1.0 and track 2 0.8,
    # which outweighs the 0.166 IoU difference.
    first = dets([0.0, 0.0, 10.0, 10.0, 0.9, 0.0], [2.0, 0.0, 12.0, 10.0, 0.7, 0.0])
    second = dets([1.5, 0.0, 11.5, 10.0, 0.9, 0.0])

    confident = Tracker(
        "hybridsort",
        new_track_score=0.6,
        direction_weight=0,
        confidence_weight=1.0,
        confirm_hits=1,
        new_track_max_iou=1,
    )
    assert confident.update(first, timestamp=0.0).ids.tolist() == [1, 2]
    assert confident.update(second, timestamp=0.1).ids.tolist() == [1]

    plain = Tracker(
        "hybridsort",
        new_track_score=0.6,
        direction_weight=0,
        confidence_weight=0.0,
        confirm_hits=1,
        new_track_max_iou=1,
    )
    assert plain.update(first, timestamp=0.0).ids.tolist() == [1, 2]
    assert plain.update(second, timestamp=0.1).ids.tolist() == [2]


def test_hybridsort_with_appearance_needs_embeddings() -> None:
    config = presets.hybridsort(appearance=True)
    assert config.appearance.by_score is True
    tracker = Tracker("hybridsort", appearance=True)
    row = dets([0.0, 0.0, 10.0, 10.0, 0.9, 0.0])
    tracker.update(row, timestamp=0.0, embeddings=np.array([[1.0, 0.0]], dtype=np.float32))
    with np.testing.assert_raises_regex(ValueError, "embeddings must be given"):
        tracker.update(row, timestamp=0.1)
