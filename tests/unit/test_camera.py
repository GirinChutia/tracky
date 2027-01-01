"""Camera motion through `Tracker.update(camera=...)`: the motion, and the checks on it.

Expected numbers are worked out by hand. The matrix maps the previous frame to this one,
``x' = a x + b y + tx`` and ``y' = c x + d y + ty``.
"""

import re
from typing import Any

import numpy as np
import pytest

from tracky import Tracker

PAN = [[1, 0, -20], [0, 1, 5]]  # 20 px left, 5 px down
ZOOM = [[2, 0, 0], [0, 2, 0]]
TURN = [[0, -1, 0], [1, 0, 0]]  # x' = -y, y' = x
NOTHING = np.empty((0, 6), np.float32)


def box_frame(x1: float, y1: float, x2: float, y2: float) -> np.ndarray[Any, Any]:
    return np.array([[x1, y1, x2, y2, 0.9, 0]], np.float32)


def lost_tracker(name: str = "bytetrack") -> Tracker:
    """A tracker that reports lost tracks, with one track of a 10 by 10 box at 0, 0."""
    tracker = Tracker(name, include=("lost",), confirm_hits=1)
    tracker.update(box_frame(0, 0, 10, 10), 0.0)
    return tracker


def test_a_pan_moves_the_track_before_it_is_predicted() -> None:
    # The centre (5, 5) moves to (-15, 10).
    tracks = lost_tracker().update(NOTHING, 0.1, camera=PAN)
    np.testing.assert_array_equal(tracks.boxes, [[-20, 5, -10, 15]])


def test_a_zoom_scales_the_centre_and_the_size() -> None:
    # The centre (5, 5) moves to (10, 10), and the size 10 becomes 20.
    tracks = lost_tracker().update(NOTHING, 0.1, camera=ZOOM)
    np.testing.assert_array_equal(tracks.boxes, [[0, 0, 20, 20]])


def test_a_quarter_turn_moves_the_centre_and_keeps_the_sizes() -> None:
    tracker = Tracker("bytetrack", include=("lost",), confirm_hits=1)
    tracker.update(box_frame(100, 50, 140, 130), 0.0)  # centre (120, 90), 40 by 80
    tracks = tracker.update(NOTHING, 0.1, camera=TURN)
    # The centre goes to (-90, 120). A turn has stretches 1, so the size stays.
    np.testing.assert_array_equal(tracks.boxes, [[-110, 80, -70, 160]])


def test_the_identity_changes_nothing() -> None:
    rng = np.random.default_rng(4)
    plain = Tracker("bytetrack", fps=10, confirm_hits=1)
    same = Tracker("bytetrack", fps=10, confirm_hits=1)
    for _ in range(40):
        corner = rng.uniform(0, 500, (3, 2))
        frame = np.c_[corner, corner + 30, rng.random(3), np.zeros(3)].astype(np.float32)
        left = plain.update(frame)
        right = same.update(frame, camera=[[1, 0, 0], [0, 1, 0]])
        for name in ("ids", "boxes", "scores", "det_index", "states"):
            np.testing.assert_array_equal(getattr(left, name), getattr(right, name))


@pytest.mark.parametrize(
    ("camera", "message"),
    [
        ([[1, 0, 0]], "camera must have shape [2, 3], got [1, 3]"),
        (np.eye(3), "camera must have shape [2, 3], got [3, 3]"),
        ([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "camera must have shape [2, 3], got 1 dimensions"),
        ([[1, 0, 0], [0, 1, np.nan]], "camera must hold finite numbers"),
        ([[1, 0, 0], [0, -1, 0]], "camera must not mirror or collapse the image"),
        ([[0.001, 0, 0], [0, 1, 0]], "camera stretch x must be between 0.01 and 100, got 0.001"),
        ([[1, 0, 0], [0, 300, 0]], "camera stretch y must be between 0.01 and 100"),
        ([[1, 0, 2e6], [0, 1, 0]], "camera tx must be between -1000000 and 1000000"),
        ([[1, 0, 0], [0, 1, -1e7]], "camera ty must be between -1000000 and 1000000"),
        ([["a", 0, 0], [0, 1, 0]], "camera must hold numbers, got dtype"),
        ([[1, 0, None], [0, 1, 0]], "camera must hold numbers, got dtype object"),
        ([[1, 0, 0], [0, 1]], "camera must be a [2, 3] array of numbers"),
    ],
)
def test_every_camera_error_names_the_camera_and_changes_nothing(
    camera: object, message: str
) -> None:
    tracker, twin = lost_tracker(), lost_tracker()
    with pytest.raises(ValueError, match=re.escape(message)):
        tracker.update(NOTHING, 0.1, camera=camera)
    assert tracker.stats == twin.stats
    assert tracker.update(NOTHING, 0.1, camera=PAN).boxes.tolist() == [[-20, 5, -10, 15]]
    assert twin.update(NOTHING, 0.1, camera=PAN).boxes.tolist() == [[-20, 5, -10, 15]]


def test_the_time_is_checked_before_the_camera() -> None:
    tracker = lost_tracker()
    with pytest.raises(ValueError, match="not after the previous frame"):
        tracker.update(NOTHING, 0.0, camera=[[np.nan, 0, 0], [0, 1, 0]])


def test_a_camera_is_keyword_only() -> None:
    with pytest.raises(TypeError):
        lost_tracker().update(NOTHING, 0.1, PAN)  # type: ignore[misc]


def test_any_array_of_numbers_gives_the_same_motion() -> None:
    matrix = np.array(PAN, dtype=np.float64)
    forms = [
        PAN,
        np.array(PAN, dtype=np.int32),
        matrix.astype(np.float32),
        np.asfortranarray(matrix),
        np.repeat(matrix, 2, axis=1)[:, ::2],
    ]
    boxes = [lost_tracker().update(NOTHING, 0.1, camera=form).boxes for form in forms]
    for other in boxes[1:]:
        np.testing.assert_array_equal(other, boxes[0])


def test_camera_layouts_with_other_strides_and_alignment_give_the_same_motion() -> None:
    matrix = np.array(PAN, dtype=np.float64)
    odd = np.ndarray((2, 3), dtype=np.float64, buffer=bytearray(64), strides=(27, 9))
    odd[:] = matrix
    misaligned = np.ndarray((2, 3), dtype=np.float64, buffer=bytearray(matrix.nbytes + 8), offset=1)
    misaligned[:] = matrix
    reversed_rows = matrix[::-1].copy()[::-1]
    assert not odd.flags.aligned
    assert not misaligned.flags.aligned
    assert reversed_rows.strides[0] < 0
    expected = lost_tracker().update(NOTHING, 0.1, camera=matrix).boxes
    for form in (np.asfortranarray(matrix), reversed_rows, odd, misaligned):
        np.testing.assert_array_equal(
            lost_tracker().update(NOTHING, 0.1, camera=form).boxes, expected
        )


def test_a_skipped_frame_keeps_its_matrix_for_the_next_frame() -> None:
    options = {"include": ("lost",), "on_bad_time": "skip", "confirm_hits": 1}
    kept, once = Tracker("bytetrack", **options), Tracker("bytetrack", **options)
    for tracker in (kept, once):
        tracker.update(box_frame(0, 0, 10, 10), 0.0)
    kept.update(NOTHING, 0.0, camera=PAN)  # skipped
    tracks = kept.update(NOTHING, 0.1, camera=ZOOM)
    # ZOOM after PAN: x' = 2 (x - 20) and y' = 2 (y + 5). The centre (5, 5) goes to
    # (-30, 20), and the size 10 becomes 20.
    expected = once.update(NOTHING, 0.1, camera=[[2, 0, -40], [0, 2, 10]])
    np.testing.assert_array_equal(tracks.boxes, [[-40, 10, -20, 30]])
    np.testing.assert_array_equal(tracks.boxes, expected.boxes)
    assert kept.stats.skipped_frames == 1


def test_without_a_matrix_the_kept_motion_still_applies() -> None:
    tracker = Tracker("bytetrack", include=("lost",), on_bad_time="skip", confirm_hits=1)
    tracker.update(box_frame(0, 0, 10, 10), 0.0)
    tracker.update(NOTHING, 0.0, camera=PAN)
    tracks = tracker.update(NOTHING, 0.1)
    np.testing.assert_array_equal(tracks.boxes, [[-20, 5, -10, 15]])


def test_reset_forgets_the_kept_motion() -> None:
    tracker = Tracker("bytetrack", include=("lost",), on_bad_time="skip", confirm_hits=1)
    tracker.update(box_frame(0, 0, 10, 10), 0.0)
    tracker.update(NOTHING, 0.0, camera=PAN)
    tracker.reset()
    tracker.update(box_frame(0, 0, 10, 10), 0.0)
    np.testing.assert_array_equal(tracker.update(NOTHING, 0.1).boxes, [[0, 0, 10, 10]])


def test_the_first_frame_checks_its_matrix_and_moves_nothing() -> None:
    tracker = Tracker("bytetrack", include=("lost",), confirm_hits=1)
    tracks = tracker.update(box_frame(0, 0, 10, 10), 0.0, camera=PAN)
    np.testing.assert_array_equal(tracks.boxes, [[0, 0, 10, 10]])
    with pytest.raises(ValueError, match="camera must not mirror"):
        tracker.update(NOTHING, 1.0, camera=[[1, 0, 0], [0, -1, 0]])


def test_a_track_survives_a_sudden_pan_only_with_the_matrix() -> None:
    # The camera jumps 300 px right: the object at x = 0 is now at x = 300.
    jump = [[1, 0, 300], [0, 1, 0]]
    moved = box_frame(300, 0, 310, 10)

    with_matrix = Tracker("botsort", confirm_hits=1)
    with_matrix.update(box_frame(0, 0, 10, 10), 0.0)
    assert with_matrix.update(moved, 0.1, camera=jump).ids.tolist() == [1]

    without = Tracker("botsort", confirm_hits=1)
    without.update(box_frame(0, 0, 10, 10), 0.0)
    assert without.update(moved, 0.1).ids.tolist() == [2]
