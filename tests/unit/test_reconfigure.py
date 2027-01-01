"""Changing a live tracker's config and options."""

import dataclasses

import numpy as np
import pytest

import tracky
from tracky import (
    AverageVelocity,
    Config,
    ConfigError,
    ConstantVelocity,
    Lifecycle,
    Match,
    ScoreLevels,
    Tracker,
    presets,
)
from tracky.config import uses_appearance

EMPTY = np.zeros((0, 6), dtype=np.float32)


def dets(*rows: list[float]) -> np.ndarray:
    """A float32 ``[N, 6]`` array, one default object if no rows are given."""
    if not rows:
        rows = [[100, 50, 140, 130, 0.9, 0]]
    return np.array(rows, dtype=np.float32)


def frame(index: int) -> np.ndarray:
    """One moving object for frame ``index``."""
    x = 100.0 + 2.0 * index
    y = 50.0 + 0.5 * index
    return dets([x, y, x + 40.0, y + 80.0, 0.9, 0])


def embedding(index: int, width: int = 4) -> np.ndarray:
    """One normalized-looking nonzero row."""
    row = np.arange(1, width + 1, dtype=np.float32)
    row[0] += index
    return row.reshape(1, width)


def test_preset_options_merge_with_earlier_ones() -> None:
    subject = Tracker("bytetrack", fps=10, max_unseen_s=2.0)
    subject.update(dets())
    subject.reconfigure(min_iou=0.4)
    assert subject._preset == "bytetrack"
    assert subject._preset_options == {"max_unseen_s": 2.0, "min_iou": 0.4}
    assert subject.config.lifecycle.max_unseen_s == 2.0
    assert subject.config.stages[0].min_similarity == 0.4
    # Existing tracks stay.
    assert subject.update(dets()).ids.tolist() == [1]

    subject.reconfigure(confirm_hits=3)
    assert subject._preset_options == {
        "max_unseen_s": 2.0,
        "min_iou": 0.4,
        "confirm_hits": 3,
    }
    assert subject.config.lifecycle.max_unseen_s == 2.0
    assert subject.config.lifecycle.confirm_hits == 3
    # The merged preset options survive a state round trip.
    assert Tracker.from_state(subject.to_state()).config == subject.config


def test_switching_presets_and_passing_a_config() -> None:
    subject = Tracker("bytetrack", fps=10, max_unseen_s=2.0)
    subject.update(dets())
    subject.reconfigure("sort", min_iou=0.2)
    assert subject._preset == "sort"
    assert subject._preset_options == {"min_iou": 0.2}
    assert subject.config.lifecycle.max_unseen_s == 0.0
    assert subject.config.scores.strong == 0.5
    assert subject.update(dets()).ids.tolist() == [1]

    config = Config(
        stages=[Match(similarity=tracky.IoU(), min_similarity=0.5)],
        scores=ScoreLevels(strong=0.5, weak=0.5, new_track=0.5),
        motion=ConstantVelocity(),
        lifecycle=Lifecycle(max_unseen_s=2.0),
    )
    subject.reconfigure(config)
    assert subject.config == config
    assert subject._preset is None
    assert subject._preset_options is None
    assert "custom config" in subject.explain()
    restored = Tracker.from_state(subject.to_state())
    assert restored.config == config
    assert restored.explain() == subject.explain()

    with pytest.raises(ConfigError, match="needs a preset name"):
        subject.reconfigure(config, min_iou=0.1)
    with pytest.raises(ConfigError, match=r"dataclasses\.replace"):
        subject.reconfigure(min_iou=0.1)


def test_invalid_and_on_bad_time_change_live() -> None:
    subject = Tracker("bytetrack", fps=10)
    invalid_row = dets([5, 5, 1, 9, 0.9, 0])
    with pytest.raises(ValueError, match="not a valid box"):
        subject.update(invalid_row)
    subject.reconfigure(invalid="drop")
    assert subject.update(invalid_row).ids.tolist() == []
    assert subject.stats.invalid_boxes == 1

    timed = Tracker("bytetrack")
    timed.update(dets(), timestamp=1.0)
    with pytest.raises(ValueError, match="not after"):
        timed.update(dets(), timestamp=0.5)
    timed.reconfigure(on_bad_time="skip")
    assert len(timed.update(dets(), timestamp=0.5)) == 0
    assert timed.stats.skipped_frames == 1
    timed.reconfigure(on_bad_time="raise")
    with pytest.raises(ValueError, match="not after"):
        timed.update(dets(), timestamp=0.5)
    assert timed.stats.skipped_frames == 1


def test_include_changes_live() -> None:
    subject = Tracker("bytetrack", fps=10, confirm_hits=1)
    subject.update(dets())
    assert subject.update(EMPTY).ids.tolist() == []
    subject.reconfigure(include=("lost", "tentative"))
    assert subject._include == ("tentative", "lost")
    out = subject.update(EMPTY)
    assert out.ids.tolist() == [1]
    assert out.states.tolist() == [2]
    subject.reconfigure(include=())
    assert subject.update(EMPTY).ids.tolist() == []


def test_image_size_changes_and_clears() -> None:
    subject = Tracker("sort", fps=10, image_size=(640, 480))
    assert subject._image_size == (640.0, 480.0)
    subject.update(dets())
    subject.reconfigure(image_size=(1280, 720))
    assert subject._image_size == (1280.0, 720.0)
    assert "image_size" in subject.explain()
    subject.reconfigure(image_size=None)
    assert subject._image_size is None
    assert "image_size" not in subject.explain()
    data = subject.to_state()
    restored = Tracker.from_state(data)
    assert restored._image_size is None
    assert restored.to_state() == data

    with_edge = Tracker("sfsort", fps=10, image_size=(1280, 720))
    with_edge.update(dets())
    before = with_edge.to_state()
    with pytest.raises(ConfigError, match="edge_margin"):
        with_edge.reconfigure(image_size=None)
    assert with_edge.to_state() == before
    # Lowering edge_margin to 0 lets the same call clear the image size.
    with_edge.reconfigure("sfsort", edge_margin=0.0, image_size=None)
    assert with_edge.config.lifecycle.edge_margin == 0.0
    assert with_edge._image_size is None
    assert Tracker.from_state(with_edge.to_state()).config == with_edge.config


def test_bad_option_values_and_config_types_are_rejected() -> None:
    subject = Tracker("bytetrack", fps=10)
    subject.update(dets())
    before = subject.to_state()
    cases: list[tuple[dict[str, object], str]] = [
        ({"invalid": "ignore"}, "invalid must be"),
        ({"on_bad_time": "drop"}, "on_bad_time must be"),
        ({"include": "lost"}, "include must hold only"),
        ({"include": ("confirmed",)}, "include must hold only"),
        ({"image_size": (0, 1)}, "image_size must be above 0"),
        ({"image_size": (1,)}, "image_size must be"),
        ({"config": 3}, "config must be a Config"),
        ({"config": "unknown"}, "unknown preset"),
        ({"config": "sort", "max_unseen_s": -1}, "max_unseen_s"),
    ]
    for kwargs, message in cases:
        with pytest.raises(ConfigError, match=message):
            subject.reconfigure(**kwargs)  # type: ignore[arg-type]
        assert subject.to_state() == before, kwargs


def test_fps_cannot_be_changed() -> None:
    subject = Tracker("bytetrack", fps=10)
    subject.update(dets())
    before = subject.to_state()
    message = "fps cannot be changed by reconfigure(); create a new Tracker"
    for value in (10.0, 20.0, None):
        with pytest.raises(ConfigError) as error:
            subject.reconfigure(fps=value)
        assert str(error.value) == message
        assert subject.to_state() == before
    # Frames still advance by the original fps after successful changes.
    subject.reconfigure(max_unseen_s=2.0)
    assert subject.update(dets()).age_s.tolist() == [pytest.approx(0.1)]


def test_native_refusal_is_a_config_error_and_keeps_state_bytes() -> None:
    subject = Tracker("bytetrack", fps=10)
    subject.update(dets([100, 50, 140, 130, 0.9, 0], [400, 50, 440, 130, 0.9, 0]))
    before = subject.to_state()
    config = subject.config

    moved = dataclasses.replace(config, motion=AverageVelocity(steps=2))
    with pytest.raises(ConfigError, match=r"motion.*needs a new tracker") as error:
        subject.reconfigure(moved)
    assert isinstance(error.value, ConfigError)
    assert subject.config == config
    assert subject.to_state() == before

    too_few = dataclasses.replace(
        config, lifecycle=dataclasses.replace(config.lifecycle, max_tracks=1)
    )
    with pytest.raises(ConfigError, match=r"max_tracks.*needs a new tracker"):
        subject.reconfigure(too_few)
    assert subject.to_state() == before

    # A history grow after observations were evicted is also refused by the engine.
    history = Tracker("ocsort", fps=10)
    for index in range(6):
        history.update(frame(index))
    history_before = history.to_state()
    history_config = history.config
    next_stage = dataclasses.replace(
        history_config.stages[0],
        prefer=[tracky.Direction(per_radian=0.2, steps=5, min_shift=1.0)],
    )
    deeper = dataclasses.replace(
        history_config,
        stages=[next_stage, *history_config.stages[1:]],
    )
    with pytest.raises(ConfigError, match=r"history.*needs a new tracker"):
        history.reconfigure(deeper)
    assert history.to_state() == history_before


def test_shrinking_max_tracks_keeps_state_and_rolls_back_embedder_failure() -> None:
    config = presets.botsort(appearance=True, max_unseen_s=0, confirm_hits=1)
    tracker = Tracker(
        dataclasses.replace(
            config,
            lifecycle=dataclasses.replace(config.lifecycle, max_tracks=2),
        ),
        fps=30,
    )
    rows = dets([0, 0, 10, 10, 0.9, 0], [100, 0, 110, 10, 0.9, 0])
    first = tracker.update(rows, embeddings=np.array([[1, 0], [0, 1]], dtype=np.float32))
    assert first.ids.tolist() == [1, 2]
    second = tracker.update(rows[:1], embeddings=np.array([[1, 0]], dtype=np.float32))
    assert second.ids.tolist() == [1]
    tracker.reconfigure(
        dataclasses.replace(
            tracker.config,
            lifecycle=dataclasses.replace(tracker.config.lifecycle, max_tracks=1),
        )
    )
    restored = Tracker.from_state(tracker.to_state())

    for frame in range(5):
        moving = dets([2.0 * frame, 0, 10.0 + 2.0 * frame, 10, 0.9, 0])
        values = np.array([[0.8, 0.6]], dtype=np.float32)
        left = tracker.update(moving, embeddings=values)
        right = restored.update(moving, embeddings=values)
        assert left.ids.tolist() == right.ids.tolist()
        assert left.boxes.tobytes() == right.boxes.tobytes()
        assert left.scores.tobytes() == right.scores.tobytes()
        assert left.det_index.tolist() == right.det_index.tolist()
        assert tracker.to_state() == restored.to_state()

    before = tracker.to_state()
    stats = tracker.stats

    def fail(image: object, boxes: np.ndarray) -> np.ndarray:
        raise ValueError("bad model")

    with pytest.raises(ValueError, match="bad model"):
        tracker.update(rows[1:], image=0, embedder=fail)
    assert tracker.stats == stats
    assert tracker.to_state() == before
    out = tracker.update(moving, embeddings=np.array([[1, 0]], dtype=np.float32))
    assert out.ids.tolist() == [1]


def test_noop_and_failed_reconfigures_keep_state_bytes_identical() -> None:
    subject = Tracker("bytetrack", fps=30, invalid="drop", include=("lost",))
    for index in range(6):
        subject.update(frame(index))
    before = subject.to_state()
    subject.reconfigure()
    assert subject.to_state() == before

    failures = [
        {"invalid": "ignore"},
        {"include": ("confirmed",)},
        {"config": 17},
        {"fps": 30.0},
        {"config": "sort", "min_iou": 2.0},
        {"motion": None},  # treated as a preset option, not a config field
    ]
    for kwargs in failures:
        with pytest.raises(ConfigError):
            subject.reconfigure(**kwargs)  # type: ignore[arg-type]
        assert subject.to_state() == before, kwargs

    config = dataclasses.replace(subject.config, motion=tracky.Stationary())
    with pytest.raises(ConfigError, match="needs a new tracker"):
        subject.reconfigure(config)
    assert subject.to_state() == before


def test_successful_reconfigure_round_trips_state_and_continues() -> None:
    subject = Tracker("bytetrack", fps=30, max_unseen_s=2.0, include=("lost",))
    for index in range(8):
        subject.update(frame(index))
    subject.reconfigure(
        "tracky",
        max_unseen_s=3.0,
        fade_s=0.5,
        min_iou=0.25,
        invalid="drop",
        on_bad_time="skip",
        include=("tentative", "lost"),
        image_size=(1280, 720),
    )
    assert subject._preset == "tracky"
    assert subject._preset_options == {
        "max_unseen_s": 3.0,
        "fade_s": 0.5,
        "min_iou": 0.25,
    }
    assert subject._image_size == (1280.0, 720.0)
    assert subject._invalid == "drop"
    assert subject._on_bad_time == "skip"
    assert subject._include == ("tentative", "lost")
    assert subject.config.lifecycle.max_unseen_s == 3.0
    assert subject.config.lifecycle.fade_s == 0.5

    data = subject.to_state()
    restored = Tracker.from_state(data)
    assert restored.to_state() == data
    assert restored.config == subject.config
    assert restored.explain() == subject.explain()
    assert restored.stats == subject.stats
    for index in range(8, 30):
        left = subject.update(frame(index))
        right = restored.update(frame(index))
        assert left.ids.tolist() == right.ids.tolist()
        assert left.boxes.tobytes() == right.boxes.tobytes()
        assert left.states.tolist() == right.states.tolist()
    assert restored.to_state() == subject.to_state()


def test_custom_config_round_trip_after_reconfigure() -> None:
    subject = Tracker("bytetrack", fps=10, invalid="drop")
    for index in range(5):
        subject.update(frame(index))
    config = dataclasses.replace(
        presets.tracky(),
        lifecycle=Lifecycle(confirm_hits=2, max_unseen_s=2.5, max_tracks=32),
        per_class={0: tracky.ClassOverride(max_unseen_s=4.0)},
        class_groups=[[0, 1]],
        stages=[
            Match(dets="strong", similarity=tracky.IoU(), min_similarity=0.25),
            Match(dets="weak", similarity=tracky.IoU(), min_similarity=0.25),
        ],
    )
    subject.reconfigure(config)
    assert subject._preset is None
    assert subject._preset_options is None
    data = subject.to_state()
    restored = Tracker.from_state(data)
    assert restored.config == config
    assert restored.to_state() == data
    assert restored._invalid == "drop"
    left = subject.update(frame(5))
    right = restored.update(frame(5))
    assert left.ids.tolist() == right.ids.tolist()
    assert left.boxes.tobytes() == right.boxes.tobytes()
    assert restored.to_state() == subject.to_state()


def test_appearance_off_and_on_keeps_memory_and_round_trips_state() -> None:
    subject = Tracker("botsort", fps=10, appearance=True)
    subject.update(dets(), embeddings=embedding(0))
    memory = subject._engine._memory()  # type: ignore[attr-defined]
    assert memory[0][1] is not None
    first = memory[0][1].copy()

    subject.reconfigure("botsort", appearance=False)
    assert not uses_appearance(subject.config)
    subject.update(dets())
    after_off = subject._engine._memory()  # type: ignore[attr-defined]
    assert after_off[0][1] is not None
    assert np.array_equal(after_off[0][1], first)

    data = subject.to_state()
    restored = Tracker.from_state(data)
    assert restored.to_state() == data
    assert restored.config == subject.config
    assert not uses_appearance(restored.config)

    subject.reconfigure("botsort", appearance=True)
    assert uses_appearance(subject.config)
    subject.update(dets(), embeddings=embedding(1))
    after_on = subject._engine._memory()  # type: ignore[attr-defined]
    assert after_on[0][1] is not None
    assert not np.array_equal(after_on[0][1], first)
    data = subject.to_state()
    assert Tracker.from_state(data).to_state() == data


def test_appearance_can_be_enabled_late_with_existing_tracks() -> None:
    subject = Tracker("bytetrack", fps=10)
    subject.update(dets())
    subject.reconfigure("botsort", appearance=True)
    subject.update(dets(), embeddings=embedding(0))
    memory = subject._engine._memory()  # type: ignore[attr-defined]
    assert memory[0][1] is not None
    assert np.allclose(memory[0][1], [1.0, 2.0, 3.0, 4.0] / np.linalg.norm([1, 2, 3, 4]))


def test_reconfigure_resets_tracks_only_when_asked() -> None:
    subject = Tracker("bytetrack", fps=10, confirm_hits=1)
    config = dataclasses.replace(
        subject.config,
        lifecycle=dataclasses.replace(subject.config.lifecycle, max_tracks=16),
    )
    subject.update(dets())
    subject.reconfigure(config)
    assert subject.update(dets()).ids.tolist() == [1]
    subject.reset()
    assert subject.update(dets()).ids.tolist() == [2]
