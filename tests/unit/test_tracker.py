"""The `Tracker` API: input, time, output and counters."""

# Test helpers pass values of many types through.
# ruff: noqa: ANN401

import math
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import tracky
from tracky import ConfigError, Track, Tracker

BOX = [100, 50, 140, 130]
ROW = [*BOX, 0.9, 0]


def dets(*rows: list[float]) -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.array(rows or [ROW], dtype=np.float32).reshape(-1, 6)


def tracker(**options: Any) -> Tracker:
    return Tracker("bytetrack", **{"fps": 10, "confirm_hits": 1} | options)


class Recorder:
    """Stands in for the engine and keeps what it was called with."""

    def __init__(self, engine: Any) -> None:
        """Wrap ``engine``."""
        self.engine = engine
        self.calls: list[tuple[np.ndarray[Any, Any], float]] = []

    def update(self, array: np.ndarray[Any, Any], time: float) -> Any:
        """Record and forward."""
        self.calls.append((array, time))
        return self.engine.update(array, time)


def recording(subject: Tracker) -> Recorder:
    recorder = Recorder(subject._engine)
    subject._engine = recorder  # type: ignore[assignment]
    return recorder


def test_output_fields() -> None:
    subject = Tracker("bytetrack", fps=10, include=("lost", "tentative"))
    tracks = subject.update(dets(ROW, [0, 0, 10, 10, 0.8, 3]))
    assert len(tracks) == 2
    expected = {
        "ids": np.int64,
        "boxes": np.float32,
        "scores": np.float32,
        "class_ids": np.int32,
        "det_index": np.int32,
        "states": np.uint8,
        "age_s": np.float32,
        "unseen_s": np.float32,
    }
    for name, dtype in expected.items():
        array = getattr(tracks, name)
        assert array.dtype == dtype, name
        assert array.shape == ((2, 4) if name == "boxes" else (2,)), name
    assert repr(tracks) == "Tracks(ids=[1, 2])"


def test_iteration_gives_plain_values() -> None:
    subject = tracker(include=("lost",))
    subject.update(dets())
    (track,) = list(subject.update(dets(ROW)))
    assert isinstance(track, Track)
    assert track.box.shape == (4,)
    np.testing.assert_allclose(track.box, BOX, rtol=1e-6)
    assert [type(v) for v in (track.id, track.score, track.class_id, track.det_index)] == [
        int,
        float,
        int,
        int,
    ]
    assert type(track.age_s) is type(track.unseen_s) is float
    assert (track.id, track.state, track.det_index) == (1, "confirmed", 0)
    assert track.age_s == pytest.approx(0.1)
    (lost,) = list(subject.update(dets()[:0]))
    assert (lost.state, lost.det_index) == ("lost", -1)
    assert lost.unseen_s == pytest.approx(0.1)


def test_earlier_tracks_never_change() -> None:
    subject = tracker()
    first = subject.update(dets())
    boxes = first.boxes.copy()
    subject.update(dets([110, 50, 150, 130, 0.9, 0]))
    np.testing.assert_array_equal(first.boxes, boxes)


@pytest.mark.parametrize(
    "value",
    [
        [ROW],
        [[*BOX, 0.9, 0.0]],
        np.array([ROW], np.float64),
        np.array([ROW], ">f4"),
        np.array([[100, 50, 140, 130, 1, 0]], np.int16),
    ],
    ids=["ints", "floats", "float64", "big-endian", "int16"],
)
def test_other_types_are_converted(value: Any) -> None:
    subject = tracker()
    calls = recording(subject).calls
    assert len(subject.update(value)) == 1
    assert calls[0][0].dtype == np.dtype(np.float32)


@pytest.mark.parametrize("step", [1, 2], ids=["contiguous", "strided"])
def test_float32_goes_straight_through_unchanged(step: int) -> None:
    source = dets(ROW, ROW)[::step]
    before = source.copy()
    subject = tracker()
    calls = recording(subject).calls
    subject.update(source)
    assert calls[0][0] is source
    np.testing.assert_array_equal(source, before)


@pytest.mark.parametrize("empty", [[], np.zeros((0, 6)), np.zeros((0, 6), np.float32)])
def test_empty_frames(empty: Any) -> None:
    assert len(tracker().update(empty)) == 0
    assert len(tracker().update(boxes=[], scores=[])) == 0


def test_public_update_methods_document_input_stability() -> None:
    assert "must not be written to" in (Tracker.update.__doc__ or "")
    assert "must not be written to" in (tracky.StreamPool.submit.__doc__ or "")


def test_detection_layouts_give_the_same_tracks() -> None:
    base = dets([0, 0, 10, 10, 0.9, 0], [100, 0, 110, 10, 0.9, 0])
    odd = np.ndarray(base.shape, dtype=np.float32, buffer=bytearray(128), strides=(33, 5))
    odd[:] = base
    misaligned = np.ndarray(
        base.shape, dtype=np.float32, buffer=bytearray(base.nbytes + 8), offset=1
    )
    misaligned[:] = base
    reversed_rows = base[::-1].copy()[::-1]
    assert not odd.flags.aligned
    assert not misaligned.flags.aligned
    assert reversed_rows.strides[0] < 0
    expected = Tracker("bytetrack", fps=30, confirm_hits=1).update(base)
    for form in (np.asfortranarray(base), reversed_rows, odd, misaligned):
        out = Tracker("bytetrack", fps=30, confirm_hits=1).update(form)
        for name in ("ids", "boxes", "scores", "class_ids", "det_index", "states"):
            np.testing.assert_array_equal(getattr(out, name), getattr(expected, name))


def test_zero_size_detections_with_odd_strides_are_empty() -> None:
    empty = np.ndarray((0, 6), dtype=np.float32, buffer=bytearray(16), strides=(25, 5))
    subject = Tracker("bytetrack", fps=30, confirm_hits=1)
    assert len(subject.update(empty)) == 0
    assert subject.stats.frames == 1


def test_separate_arrays() -> None:
    subject = tracker()
    tracks = subject.update(boxes=[BOX, [0, 0, 10, 10]], scores=[0.9, 0.8])
    assert tracks.class_ids.tolist() == [0, 0]
    tracks = subject.update(boxes=np.array([BOX]), scores=[0.9], class_ids=np.array([0]))
    assert tracks.ids.tolist() == [1]
    other = tracker().update(boxes=[BOX], scores=[0.9], class_ids=[7])
    assert other.class_ids.tolist() == [7]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dets": np.zeros((2, 5), np.float32)}, r"dets must have shape \[N, 6\], got \(2, 5\)"),
        ({"dets": np.zeros(6, np.float32)}, r"dets must have shape \[N, 6\]"),
        ({"dets": [["a"] * 6]}, "dets must hold numbers"),
        ({"dets": np.zeros((1, 6), bool)}, "dets must hold numbers"),
        ({"dets": [ROW], "scores": [1]}, "either dets or boxes="),
        ({"dets": [ROW], "boxes": [BOX]}, "either dets or boxes="),
        ({"dets": dets(), "class_ids": [1]}, "either dets or boxes="),
        ({}, "needs dets, or boxes= and scores="),
        ({"boxes": [BOX]}, "needs dets, or boxes= and scores="),
        ({"boxes": [BOX[:3]], "scores": [1]}, r"boxes must have shape \[N, 4\]"),
        ({"boxes": [BOX], "scores": [1, 1]}, r"scores must have shape \[1\]"),
        ({"boxes": [BOX], "scores": 1}, r"scores must have shape \[1\]"),
        ({"boxes": [BOX], "scores": [1], "class_ids": [[0]]}, r"class_ids must have shape"),
    ],
)
def test_bad_shapes_and_types(kwargs: dict[str, Any], message: str) -> None:
    subject = tracker()
    with pytest.raises(ValueError, match=message):
        subject.update(**kwargs)
    assert subject.stats.frames == 0


def test_shape_is_checked_before_time() -> None:
    with pytest.raises(ValueError, match="shape"):
        Tracker("sort").update(np.zeros((1, 5), np.float32))


def test_invalid_box_message() -> None:
    with pytest.raises(ValueError, match=r"x") as error:
        tracker().update(dets([5, 5, 1, 9, 0.9, 0]))
    assert str(error.value) == (
        "dets[0] is not a valid box: [5.0, 5.0, 1.0, 9.0]. "
        "Use Tracker(..., invalid='drop') to ignore such boxes"
    )


def test_drop_invalid() -> None:
    subject = tracker(invalid="drop")
    tracks = subject.update(dets([5, 5, 1, 9, 0.9, 0], ROW))
    assert tracks.det_index.tolist() == [1]
    assert subject.stats.invalid_boxes == 1


ROUNDED = [1 + 1e-9, 2**24 + 1, -(2**24) - 1]


@pytest.mark.parametrize("class_id", ROUNDED)
@pytest.mark.parametrize("separate", [True, False])
def test_classes_are_never_rounded(class_id: float, separate: bool) -> None:
    def update(subject: Tracker) -> Any:
        if separate:
            return subject.update(
                boxes=[[0, 0, 5, 5], BOX], scores=[0.9, 0.9], class_ids=np.array([0, class_id])
            )
        given = np.array([[0, 0, 5, 5, 0.9, 0], [*BOX, 0.9, class_id]])
        before = given.copy()
        try:
            return subject.update(given)
        finally:
            np.testing.assert_array_equal(given, before)

    value = np.array([0, class_id])[1].item()
    with pytest.raises(ValueError, match=r"^dets\[1\] has class") as error:
        update(tracker())
    assert repr(value) in str(error.value)
    subject = tracker(invalid="drop")
    assert update(subject).det_index.tolist() == [0]
    assert subject.stats.invalid_boxes == 1


def test_earlier_invalid_row_is_reported_first() -> None:
    with pytest.raises(ValueError, match=r"^dets\[0\] is not a valid box"):
        tracker().update(np.array([[5, 5, 1, 9, 0.9, 0], [*BOX, 0.9, 1 + 1e-9]]))


def test_large_but_valid_class() -> None:
    tracks = tracker().update(boxes=[BOX], scores=[0.9], class_ids=np.array([2**24]))
    assert tracks.class_ids.tolist() == [2**24]


def test_huge_numbers_are_invalid_not_a_warning() -> None:
    with pytest.raises(ValueError, match="not a valid box"):
        tracker().update(np.array([[0, 0, 1e300, 5, 0.9, 0]]))


def test_fps_times_follow_the_frame_index() -> None:
    subject = tracker(fps=4)
    subject.update(dets())
    assert subject.update(dets()).age_s.tolist() == [0.25]
    with pytest.raises(ValueError, match="not a valid"):
        subject.update(dets([5, 5, 1, 9, 0.9, 0]))
    with pytest.raises(ValueError, match="shape"):
        subject.update(np.zeros((1, 5)))
    # The rejected frames did not move the index, and an empty one does.
    assert subject.update(dets()).age_s.tolist() == [0.5]
    subject.update([])
    assert subject.update(dets()).age_s.tolist() == [1.0]


def test_reset() -> None:
    subject = tracker()
    subject.update(dets())
    subject.update(dets())
    stats = subject.stats
    subject.reset()
    assert subject.stats == stats
    tracks = subject.update(dets())
    assert (tracks.ids.tolist(), tracks.age_s.tolist()) == ([2], [0.0])


def test_timestamps() -> None:
    subject = Tracker("bytetrack")
    subject.update(dets(), timestamp=1_700_000_000.0)
    assert subject.update(dets(), 1_700_000_000.5).age_s.tolist() == [0.5]


@pytest.mark.parametrize(
    "timestamp",
    [b"1.5", bytearray(b"1.5"), "1.5", [1.5]],
    ids=["bytes", "bytearray", "str", "list"],
)
def test_non_real_timestamps_raise_type_error(timestamp: Any) -> None:
    subject = Tracker("bytetrack")
    with pytest.raises(TypeError, match=f"must be real number, not {type(timestamp).__name__}"):
        subject.update(dets(), timestamp=timestamp)
    assert subject.stats.frames == 0


def test_time_needs_exactly_one_source() -> None:
    with pytest.raises(ValueError, match="needs a timestamp"):
        Tracker("bytetrack").update(dets())
    with pytest.raises(ValueError, match="not both"):
        tracker().update(dets(), timestamp=1.0)


@pytest.mark.parametrize("time", [math.inf, math.nan])
def test_time_must_be_finite(time: float) -> None:
    subject = Tracker("bytetrack", on_bad_time="skip")
    with pytest.raises(ValueError, match="finite"):
        subject.update(dets(), timestamp=time)


def test_time_must_advance() -> None:
    subject = Tracker("bytetrack")
    subject.update(dets(), 1.0)
    with pytest.raises(ValueError, match="not after"):
        subject.update(dets(), 1.0)
    assert subject.stats.frames == 1


def test_skip_bad_time() -> None:
    subject = Tracker("bytetrack", on_bad_time="skip")
    subject.update(dets(), 1.0)
    assert len(subject.update(dets(), 0.5)) == 0
    assert (subject.stats.frames, subject.stats.skipped_frames) == (1, 1)


def test_stats() -> None:
    subject = tracker()
    subject.update(dets(ROW, [0, 0, 5, 5, 0.05, 0]))
    assert subject.stats == tracky.Stats(1, 0, 0, 1, 1, 0, 0, 0, 0)
    assert subject.stats.ignored_boxes == 1


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"fps": 0}, "fps must be above 0"),
        ({"fps": -1}, "fps must be at least 0"),
        ({"fps": math.inf}, "fps must be finite"),
        ({"fps": True}, "fps must be a number"),
        ({"fps": "30"}, "fps must be a number"),
        ({"invalid": "ignore"}, "invalid must be 'raise' or 'drop'"),
        ({"on_bad_time": "drop"}, "on_bad_time must be 'raise' or 'skip'"),
        ({"include": "lost"}, "include must hold only"),
        ({"include": ("confirmed",)}, "include must hold only"),
    ],
)
def test_bad_tracker_options(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Tracker("bytetrack", **options)


def test_config_must_be_a_config_or_name() -> None:
    with pytest.raises(ConfigError, match="config must be"):
        Tracker(3)  # type: ignore[call-overload]


def test_reserved_names() -> None:
    subject = tracker()
    # `camera` and `embeddings` are arguments now (see test_camera.py, test_appearance.py).
    with pytest.raises(TypeError):
        subject.update(dets(), appearance=None)


def test_config_reaches_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(tracky._core, "_Engine", lambda **kwargs: seen.update(kwargs))
    config = tracky.Config(
        scores=tracky.ScoreLevels(strong=0.7, weak=0.2, new_track=0.8),
        motion=tracky.ConstantVelocity(
            position_noise=1,
            velocity_noise=2,
            detection_noise=3,
            start_position_noise=4,
            start_velocity_noise=5,
        ),
        stages=[
            tracky.Match(similarity=tracky.Score() * tracky.IoU(0.3), min_similarity=0.4),
            tracky.Match(dets="weak", tracks=("confirmed",)),
            tracky.Match(dets="any", tracks=("lost",)),
        ],
        lifecycle=tracky.Lifecycle(confirm_hits=3, max_unseen_s=4, max_tracks=5),
        same_class=False,
    )
    Tracker(config, include=("lost",), invalid="drop")
    assert isinstance(seen.pop("meta"), bytes)
    assert seen == {
        "strong": 0.7,
        "weak": 0.2,
        "new_track": 0.8,
        "strong_per_tenfold": 0.0,
        "new_track_per_tenfold": 0.0,
        "geometry": 0,
        "motion": (0, [1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 2.5, 0.25, 0.0]),
        "replay_gaps": False,
        "stages": [
            (1, 15, [(0, 0.3), (1, 0.0)], 0.4, 0.0, []),
            (2, 2, [(0, 0.0)], 0.2, 0.0, []),
            (3, 4, [(0, 0.0)], 0.2, 0.0, []),
        ],
        "confirm_hits": 3,
        "max_unseen_s": 4.0,
        "new_track_max_iou": 1.0,
        "max_tracks": 5,
        "same_class": False,
        "include": 4,
        "drop_invalid": True,
        "skip_bad_time": False,
        "fps": None,
        "edge_margin": 0.0,
        "edge_unseen_s": 1.0,
        "fade_s": 0.0,
        "fade_to": 0.5,
        "reentry_unseen_s": 0.0,
        "reentry_margin": 0.0,
        "reentry_min_pan": 0.35,
        "reentry_pan_tau_s": 3.0,
        "image_size": None,
        "appearance": None,
        "per_class": [],
        "class_groups": [],
    }
    Tracker(config, include=("tentative",), on_bad_time="skip", fps=25)
    assert (seen["include"], seen["drop_invalid"], seen["skip_bad_time"]) == (1, False, True)
    assert seen["fps"] == 25.0


def test_new_blocks_reach_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(tracky._core, "_Engine", lambda **kwargs: seen.update(kwargs))
    config = tracky.Config(
        scores=tracky.ScoreLevels(
            strong=0.7,
            weak=0.2,
            new_track=0.6,
            strong_per_tenfold=-0.1,
            new_track_per_tenfold=0.2,
        ),
        motion=tracky.ConstantVelocity(replay_gaps=True),
        stages=[
            tracky.Match(
                similarity=tracky.Score() * tracky.BBSI(),
                min_similarity=0.4,
                min_similarity_per_tenfold=0.05,
                prefer=[tracky.Direction(per_radian=0.5, steps=2)],
            ),
            tracky.Match(dets="weak", similarity=tracky.IoU(0.1, track_box="last_seen")),
        ],
        lifecycle=tracky.Lifecycle(edge_margin=0.1, edge_unseen_s=0.5, new_track_max_iou=0.5),
    )
    Tracker(config, image_size=(640, np.int32(480)))
    assert (seen["strong_per_tenfold"], seen["new_track_per_tenfold"]) == (-0.1, 0.2)
    assert seen["replay_gaps"] is True
    assert seen["stages"] == [
        (1, 15, [(3, 0.0), (1, 0.0)], 0.4, 0.05, [(0, 0.5, 2.0, 1.0)]),
        (2, 15, [(2, 0.1)], 0.2, 0.0, []),
    ]
    assert (seen["edge_margin"], seen["edge_unseen_s"]) == (0.1, 0.5)
    assert seen["new_track_max_iou"] == 0.5
    assert seen["image_size"] == (640.0, 480.0)
    Tracker("cbiou", motion_steps=3)
    assert (seen["motion"], seen["replay_gaps"]) == ((1, [3.0]), False)
    Tracker("sfsort", image_size=(1, 1))
    assert (seen["motion"], seen["replay_gaps"]) == ((2, []), False)


@pytest.mark.parametrize(
    ("size", "message"),
    [
        (640, "image_size must be a list or tuple, got 640"),
        ((640,), r"image_size must be \(width, height\)"),
        ((640, 0), r"image_size must be above 0, got \(640, 0\)"),
        ((-1, 480), "image_size must be at least 0"),
        ((640, math.inf), "image_size must be finite"),
        ((640, "480"), "image_size must be a number"),
    ],
)
def test_bad_image_size(size: Any, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Tracker("bytetrack", image_size=size)


def test_an_edge_margin_needs_the_image_size() -> None:
    with pytest.raises(ConfigError, match=r"image_size=\(width, height\).*or set edge_margin=0"):
        Tracker("sfsort")
    Tracker("sfsort", edge_margin=0)


def test_import_is_quick() -> None:
    # Time beyond NumPy, the best of several fresh interpreters. The target is 50 ms.
    code = (
        "import time, numpy; start = time.perf_counter(); import tracky; "
        "print(time.perf_counter() - start)"
    )
    times = [
        float(
            subprocess.run(
                [sys.executable, "-c", code], check=True, capture_output=True, text=True
            ).stdout
        )
        for _ in range(5)
    ]
    assert min(times) < 0.05


@pytest.mark.parametrize("prefer", [[], [tracky.Direction()]], ids=["no direction", "direction"])
def test_a_direction_does_not_change_a_choice_without_one(prefer: list[tracky.Direction]) -> None:
    """Two tracks at rest. The detection at x=2 must keep track 1, with or without a Direction.

    Before, every pair got a flat bonus, so two weak pairs beat one strong pair here.
    """
    config = tracky.Config(
        scores=tracky.ScoreLevels(strong=0.6, weak=0.6),
        stages=[tracky.Match(min_similarity=0.3, prefer=prefer)],
    )
    subject = Tracker(config)

    def box(x: float) -> list[float]:
        return [x, 0, x + 100, 100, 0.9, 0]

    subject.update(dets(box(0), box(45)), timestamp=0.0)
    out = subject.update(dets(box(2), box(-45)), timestamp=0.1)
    ids = dict(zip(out.det_index.tolist(), out.ids.tolist(), strict=True))
    assert ids[0] == 1


def test_a_tiny_pair_behind_a_moving_track_keeps_its_id() -> None:
    # The similarity is 0.5 * 1e-42. Behind the track, its direction takes the pair
    # below 0, so only the floor keeps it allowed. The floor must not round to 0.
    config = tracky.Config(
        scores=tracky.ScoreLevels(strong=0.0, weak=0.0),
        motion=tracky.Stationary(),
        stages=[
            tracky.Match(
                similarity=tracky.IoU() * tracky.Score(),
                min_similarity=0.0,
                prefer=[tracky.Direction(steps=1, min_shift=0.0)],
            )
        ],
    )
    subject = Tracker(config)
    subject.update(dets([0, 0, 10, 10, 0.9, 0]), timestamp=0.0)
    subject.update(dets([2, 0, 12, 10, 0.9, 0]), timestamp=1.0)
    out = subject.update(dets([0, 0, 8, 10, 1e-42, 0]), timestamp=2.0)
    assert out.ids.tolist() == [1]


def test_a_replay_over_an_absurd_gap_stays_finite() -> None:
    # Replaying 1e10 seconds overflows float32, so the track keeps its ordinary prediction.
    config = tracky.Config(
        scores=tracky.ScoreLevels(strong=0.6, weak=0.6),
        motion=tracky.ConstantVelocity(replay_gaps=True),
        stages=[tracky.Match(min_similarity=0.0)],
        lifecycle=tracky.Lifecycle(max_unseen_s=1e308),
    )
    subject = Tracker(config)
    subject.update(dets([0, 0, 1.5, 1.5, 0.9, 0]), timestamp=0.0)
    subject.update(np.zeros((0, 6), np.float32), timestamp=1e10)
    out = subject.update(dets([0, 0, 1e5, 1e5, 0.9, 0]), timestamp=2e10)
    assert out.det_index.tolist() == [0]
    assert np.isfinite(out.boxes).all()
