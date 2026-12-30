"""BoostTrack++'s preset and its new blocks behave as described by the paper."""

import numpy as np

from tracky import Tracker, presets


def dets(*rows: list[float]) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def test_boosttrack_needs_three_hits_by_default() -> None:
    tracker = Tracker("boosttrack")
    row = dets([0.0, 0.0, 10.0, 10.0, 0.9, 0.0])
    assert tracker.update(row, timestamp=0.0).ids.tolist() == []
    assert tracker.update(row, timestamp=0.1).ids.tolist() == []
    assert tracker.update(row, timestamp=0.2).ids.tolist() == [1]


def test_boosttrack_shape_prefers_equal_aspects_over_a_higher_iou() -> None:
    # Track [0, 0, 10, 10]. Detection A [2, 0, 12, 10] has IoU 0.667 and shape 1.
    # Detection B [0, -1.5, 10, 11.5] has IoU 0.769 and shape exp(-3/13) = 0.794.
    # Without Shape, B wins on IoU. With weight 1, A gets 1.667 and B 1.563, so A wins.
    first = dets([0.0, 0.0, 10.0, 10.0, 0.9, 0.0])
    a = [2.0, 0.0, 12.0, 10.0, 0.9, 0.0]
    b = [0.0, -1.5, 10.0, 11.5, 0.9, 0.0]
    second = dets(a, b)

    shaped = Tracker(
        "boosttrack",
        confirm_hits=1,
        buffer=0,
        min_iou=0.2,
        shape_weight=1.0,
        mahalanobis_weight=0,
    )
    assert shaped.update(first, timestamp=0.0).ids.tolist() == [1]
    out = shaped.update(second, timestamp=0.1)
    assert out.det_index[out.ids.tolist().index(1)] == 0

    plain = Tracker(
        "boosttrack",
        confirm_hits=1,
        buffer=0,
        min_iou=0.2,
        shape_weight=0,
        mahalanobis_weight=0,
    )
    assert plain.update(first, timestamp=0.0).ids.tolist() == [1]
    out = plain.update(second, timestamp=0.1)
    assert out.det_index[out.ids.tolist().index(1)] == 1


def test_boosttrack_mahalanobis_prefers_the_uncertain_larger_track() -> None:
    # A 10x10 track and a 12x12 track both at [0, 0]. Detection [0, 0, 11.8, 10]
    # has IoU 0.847 with the small track and 0.819 with the large one, so IoU favours
    # the small track. The large track's innovation variance is larger, so with
    # weight 10 the Mahalanobis cue outweighs the IoU difference and it wins.
    first = dets([0.0, 0.0, 10.0, 10.0, 0.9, 0.0], [0.0, 0.0, 12.0, 12.0, 0.9, 0.0])
    second = dets([0.0, 0.0, 11.8, 10.0, 0.9, 0.0])

    plain = Tracker(
        "boosttrack",
        confirm_hits=1,
        buffer=0,
        min_iou=0.2,
        shape_weight=0,
        mahalanobis_weight=0,
    )
    assert plain.update(first, timestamp=0.0).ids.tolist() == [1, 2]
    assert plain.update(second, timestamp=0.1).ids.tolist() == [1]

    uncertain = Tracker(
        "boosttrack",
        confirm_hits=1,
        buffer=0,
        min_iou=0.2,
        shape_weight=0,
        mahalanobis_weight=10.0,
    )
    assert uncertain.update(first, timestamp=0.0).ids.tolist() == [1, 2]
    assert uncertain.update(second, timestamp=0.1).ids.tolist() == [2]


def test_boosttrack_with_appearance_needs_embeddings() -> None:
    config = presets.boosttrack(appearance=True)
    assert config.appearance.by_score is True
    tracker = Tracker("boosttrack", appearance=True)
    row = dets([0.0, 0.0, 10.0, 10.0, 0.9, 0.0])
    tracker.update(row, timestamp=0.0, embeddings=np.array([[1.0, 0.0]], dtype=np.float32))
    with np.testing.assert_raises_regex(ValueError, "embeddings must be given"):
        tracker.update(row, timestamp=0.1)
