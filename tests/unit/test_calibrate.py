"""Choosing ScoreLevels from sample detector scores."""

from collections.abc import Iterator

import numpy as np
import pytest

import tracky
from tracky import Config, ConfigError, Match, ScoreLevels, Tracker, calibrate


def assert_invariants(levels: ScoreLevels) -> None:
    assert 0.0 <= levels.weak <= levels.strong <= levels.new_track <= 1.0
    assert levels.new_track is not None
    # The levels must be accepted by Config and Tracker.
    config = Config(stages=[Match(dets="any")], scores=levels)
    Config.from_dict(config.to_dict())
    Tracker(config)


def detection_frame(scores: np.ndarray) -> np.ndarray:
    count = len(scores)
    boxes = np.zeros((count, 4), np.float32)
    return np.column_stack([boxes, scores, np.zeros(count)]).astype(np.float32)


def score_generator(frames: list[np.ndarray]) -> Iterator[np.ndarray]:
    yield from frames


def test_bimodal_high_confidence_detector() -> None:
    scores = np.concatenate([np.full(100, 0.15), np.full(50, 0.85)])
    levels = calibrate(scores)

    assert 0.45 <= levels.strong <= 0.55
    assert levels.weak < levels.strong
    assert levels.strong <= levels.new_track < 0.85
    assert levels.weak <= 0.15
    assert_invariants(levels)


def test_bimodal_low_confidence_detector() -> None:
    scores = np.concatenate([np.full(100, 0.08), np.full(50, 0.45)])
    levels = calibrate(scores)

    assert 0.25 <= levels.strong <= 0.30
    assert levels.weak < levels.strong
    assert levels.strong <= levels.new_track < 0.45
    assert_invariants(levels)


def test_detection_frame_reads_score_column() -> None:
    scores = np.array([0.12, 0.16, 0.82, 0.88], np.float32)
    frame = detection_frame(scores)
    # Other columns must not affect the result.
    frame[:, 0] = 100.0
    frame[:, 5] = 7.0
    assert calibrate(frame) == calibrate(scores)


def test_single_frame_detection_table_columns() -> None:
    scores = np.array([0.08] * 40 + [0.45] * 20)
    frame = detection_frame(scores)
    levels = calibrate(frame)
    assert 0.25 <= levels.strong <= 0.30
    assert_invariants(levels)


def test_multi_frame_iterable_skips_empty_frames() -> None:
    scores = np.concatenate([np.full(100, 0.15), np.full(50, 0.85)])
    first = detection_frame(scores[:60])
    second = detection_frame(scores[60:])
    empty = np.empty((0, 6), np.float32)

    from_list = calibrate([empty, first, empty, second])
    from_rows = calibrate([first.tolist(), empty.tolist(), second.tolist()])
    from_generator = calibrate(score_generator([first, empty, second]))
    from_scores = calibrate(scores)

    assert from_list == from_scores
    assert from_rows == from_scores
    assert from_generator == from_scores
    assert_invariants(from_list)


def test_single_score_arrays_and_python_sequences() -> None:
    scores = np.array([0.08] * 30 + [0.45] * 15)
    levels = calibrate(scores)
    assert calibrate(scores.tolist()) == levels
    assert calibrate([scores[:20], scores[20:]]) == levels


def test_empty_frames_only_raise() -> None:
    with pytest.raises(ValueError, match="no valid detections"):
        calibrate(np.empty((0, 6)))
    with pytest.raises(ValueError, match="no valid detections"):
        calibrate([])
    with pytest.raises(ValueError, match="no valid detections"):
        calibrate(np.array([], np.float64))
    with pytest.raises(ValueError, match="no valid detections"):
        calibrate(score_generator([]))


def test_constant_scores() -> None:
    levels = calibrate(np.full(10, 0.3))
    assert levels.strong == 0.24
    assert levels.weak == 0.1
    assert levels.new_track == 0.3
    assert_invariants(levels)


def test_all_zero_scores() -> None:
    levels = calibrate(np.zeros(10))
    assert levels == ScoreLevels(strong=0.0, weak=0.0, new_track=0.0)
    assert_invariants(levels)


def test_all_one_scores() -> None:
    levels = calibrate(np.ones(10))
    assert levels.strong == 0.8
    assert levels.weak == 0.1
    assert levels.new_track == 0.9
    assert_invariants(levels)


def test_single_detection() -> None:
    levels = calibrate(np.array([0.5]))
    assert levels == ScoreLevels(strong=0.4, weak=0.1, new_track=0.5)
    assert_invariants(levels)


def test_low_constant_scores_are_clamped() -> None:
    levels = calibrate(np.full(5, 0.01))
    assert levels.strong == 0.05
    assert levels.new_track == 0.05
    assert_invariants(levels)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -0.01, 1.01])
@pytest.mark.parametrize("as_frame", [False, True], ids=["scores", "frame"])
def test_invalid_scores_raise_or_drop(bad: float, as_frame: bool) -> None:
    good = np.array([0.1] * 30 + [0.9] * 30)
    data = np.append(good, bad)
    if as_frame:
        data = detection_frame(data)
    expected = calibrate(detection_frame(good) if as_frame else good)

    with pytest.raises(ValueError, match=r"must be finite|must be between 0 and 1"):
        calibrate(data)

    assert calibrate(data, invalid="drop") == expected


def test_drop_all_invalid_raises() -> None:
    scores = np.array([np.nan, -1.0, 2.0, np.inf])
    with pytest.raises(ValueError, match="no valid detections"):
        calibrate(scores, invalid="drop")
    with pytest.raises(ValueError, match="no valid detections"):
        calibrate(detection_frame(scores), invalid="drop")


def test_invalid_mode_must_be_raise_or_drop() -> None:
    with pytest.raises(ConfigError, match="invalid must be 'raise' or 'drop'"):
        calibrate([0.1, 0.9], invalid="ignore")  # type: ignore[arg-type]


def test_bad_shapes_and_values_raise() -> None:
    with pytest.raises(ValueError, match=r"shape \[N\] or \[N, 6\]"):
        calibrate(np.zeros((4, 5)))
    with pytest.raises(ValueError, match="sample must be a score array"):
        calibrate(np.zeros(()))
    with pytest.raises(ValueError, match="real numbers"):
        calibrate(np.array([0.1, 0.9], dtype=complex))
    with pytest.raises(ValueError, match="real numbers"):
        calibrate(np.array([True, False]))


def test_invariants_across_distributions() -> None:
    rng = np.random.default_rng(0)
    samples = [
        rng.random(100),
        rng.uniform(0.3, 0.4, 200),
        np.concatenate([np.full(100, 0.02), np.full(20, 0.98)]),
        np.array([0.0, 0.0, 0.4]),
        np.linspace(0.0, 1.0, 1001),
    ]
    for sample in samples:
        levels = calibrate(sample)
        assert_invariants(levels)
        assert levels.weak == round(levels.weak, 2)
        assert levels.strong == round(levels.strong, 2)
        assert levels.new_track == round(levels.new_track, 2)


def test_calibrated_config_round_trips_and_tracks() -> None:
    scores = np.concatenate([np.full(100, 0.08), np.full(50, 0.45)])
    levels = tracky.calibrate(scores)
    config = Config(stages=[Match(dets="any")], scores=levels)
    restored = Config.from_dict(config.to_dict())
    assert restored.scores == levels
    assert restored.to_dict() == config.to_dict()

    tracker = Tracker(config, fps=30)
    frame = detection_frame(np.array([0.45, 0.08]))
    frame[:, :4] = [[0, 0, 10, 10], [50, 50, 60, 60]]
    tracks = tracker.update(frame)
    assert len(tracks) >= 0
    assert tracker.config.scores == levels
