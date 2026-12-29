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
    return Tracker("bytetrack", **{"fps": 10} | options)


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
    assert subject.stats == tracky.Stats(1, 0, 0, 1, 1, 0, 0)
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
    with pytest.raises(NotImplementedError, match=r"v0.2"):
        subject.reconfigure(max_unseen_s=1)
    for name in ("camera", "embeddings"):
        with pytest.raises(TypeError):
            subject.update(dets(), **{name: None})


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
    assert seen == {
        "strong": 0.7,
        "weak": 0.2,
        "new_track": 0.8,
        "motion": (1.0, 2.0, 3.0, 4.0, 5.0),
        "stages": [
            (1, 7, [(0, 0.3), (1, 0.0)], 0.4),
            (2, 2, [(0, 0.0)], 0.2),
            (3, 4, [(0, 0.0)], 0.2),
        ],
        "confirm_hits": 3,
        "max_unseen_s": 4.0,
        "max_tracks": 5,
        "same_class": False,
        "include": 4,
        "drop_invalid": True,
        "skip_bad_time": False,
        "fps": None,
    }
    Tracker(config, include=("tentative",), on_bad_time="skip", fps=25)
    assert (seen["include"], seen["drop_invalid"], seen["skip_bad_time"]) == (1, False, True)
    assert seen["fps"] == 25.0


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
