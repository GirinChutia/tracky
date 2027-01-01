"""Custom Python similarity blocks: views, factors, validation and errors."""

# Callbacks are deliberately written without exact view types in the tests.
# ruff: noqa: ANN401

import functools
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import tracky
from tracky import (
    Appearance,
    AppearanceMemory,
    Config,
    ConfigError,
    Custom,
    HeightOverlap,
    IoU,
    Match,
    Score,
    ScoreLevels,
    Tracker,
    _saving,
    _state,
)

ONE_LEVEL = ScoreLevels(strong=0.5, weak=0.5)


def dets(*rows: list[float]) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def config(similarity: Any, **changes: Any) -> Config:
    return Config(
        stages=[Match(similarity=similarity, min_similarity=0.2)],
        scores=ONE_LEVEL,
        **changes,
    )


def same_lane(tracks: Any, dets: Any, pairs: npt.NDArray[np.int32]) -> npt.NDArray[np.float32]:
    def lane(boxes: npt.NDArray[np.float32]) -> npt.NDArray[np.int32]:
        return np.where((boxes[:, 0] + boxes[:, 2]) / 2 < 100, 0, 1).astype(np.int32)

    return (lane(tracks.boxes[pairs[:, 0]]) == lane(dets.boxes[pairs[:, 1]])).astype(np.float32)


def ones(tracks: Any, dets: Any, pairs: npt.NDArray[np.int32]) -> npt.NDArray[np.float32]:
    return np.ones(len(pairs), dtype=np.float32)


def test_same_lane_runs_end_to_end_and_once_per_stage() -> None:
    calls: list[dict[str, Any]] = []

    def callback(tracks: Any, dets: Any, pairs: npt.NDArray[np.int32]) -> npt.NDArray[np.float32]:
        calls.append(
            {
                "ids": tracks.ids.copy(),
                "boxes": tracks.boxes.copy(),
                "scores": tracks.scores.copy(),
                "class_ids": tracks.class_ids.copy(),
                "states": tracks.states.copy(),
                "det_boxes": dets.boxes.copy(),
                "det_scores": dets.scores.copy(),
                "det_class_ids": dets.class_ids.copy(),
                "pairs": pairs.copy(),
                "dtypes": (
                    tracks.ids.dtype,
                    tracks.boxes.dtype,
                    tracks.scores.dtype,
                    tracks.class_ids.dtype,
                    tracks.states.dtype,
                    dets.boxes.dtype,
                    dets.scores.dtype,
                    dets.class_ids.dtype,
                    pairs.dtype,
                ),
            }
        )
        return same_lane(tracks, dets, pairs)

    tracker = Tracker(config(IoU() * Custom(callback)), fps=30)
    # First frame has no tracks, so no candidate pairs and no call.
    out = tracker.update(dets([20, 0, 40, 20, 0.9, 0], [120, 0, 140, 20, 0.9, 0]))
    assert out.ids.tolist() == [1, 2]
    assert len(calls) == 0

    # The second frame has pairs; the callback is called once for the stage.
    out = tracker.update(dets([21, 0, 41, 20, 0.9, 0], [121, 0, 141, 20, 0.9, 0]))
    assert out.ids.tolist() == [1, 2]
    assert len(calls) == 1
    seen = calls[0]
    assert seen["ids"].tolist() == [1, 2]
    assert seen["boxes"].shape == (2, 4)
    assert seen["boxes"].dtype == np.float32
    np.testing.assert_allclose(seen["scores"], [0.9, 0.9])
    assert seen["scores"].dtype == np.float32
    assert seen["class_ids"].tolist() == [0, 0]
    assert seen["class_ids"].dtype == np.int32
    assert seen["states"].tolist() == [1, 1]
    assert seen["states"].dtype == np.uint8
    assert seen["det_boxes"].shape == (2, 4)
    assert seen["det_boxes"].dtype == np.float32
    np.testing.assert_allclose(seen["det_scores"], [0.9, 0.9])
    assert seen["det_scores"].dtype == np.float32
    assert seen["det_class_ids"].tolist() == [0, 0]
    assert seen["det_class_ids"].dtype == np.int32
    assert seen["pairs"].shape == (2, 2)
    assert seen["pairs"].dtype == np.int32
    assert seen["dtypes"] == (
        np.int64,
        np.float32,
        np.float32,
        np.int32,
        np.uint8,
        np.float32,
        np.float32,
        np.int32,
        np.int32,
    )
    assert all(0 <= row < 2 and 0 <= col < 2 for row, col in seen["pairs"])
    assert seen["pairs"].tolist() == [[0, 0], [1, 1]]

    # A frame with no overlapping pairs, and an empty frame, call nothing.
    tracker.update(dets([500, 500, 520, 520, 0.9, 0]))
    tracker.update(np.zeros((0, 6), dtype=np.float32))
    assert len(calls) == 1


def test_same_lane_prunes_cross_lane_pairs() -> None:
    tracker = Tracker(config(IoU() * Custom(same_lane)), fps=30)
    out = tracker.update(dets([80, 0, 100, 10, 0.9, 0]))
    assert out.ids.tolist() == [1]

    # IoU is 1/3, above the 0.2 minimum, but the track is left of x=100 and the
    # detection is right of it, so same_lane returns 0 and prunes the pair.
    out = tracker.update(dets([90, 0, 110, 10, 0.9, 0]))
    assert out.ids.tolist() == [2]
    assert out.det_index.tolist() == [0]


def test_custom_combines_with_score_and_height_overlap() -> None:
    calls = 0

    def callback(tracks: Any, dets: Any, pairs: npt.NDArray[np.int32]) -> npt.NDArray[np.float32]:
        nonlocal calls
        calls += 1
        return np.ones(len(pairs), dtype=np.float32)

    scored = config(IoU() * Score() * Custom(callback))
    assert repr(scored.stages[0].similarity) == "IoU(buffer=0.0) * Score() * Custom(callback)"
    tracker = Tracker(scored, fps=30)
    tracker.update(dets([0, 0, 10, 10, 0.9, 0]))
    out = tracker.update(dets([0, 0, 10, 10, 0.85, 0]))
    assert out.ids.tolist() == [1]
    assert calls == 1

    overlapped = Config(
        stages=[Match(similarity=IoU() * HeightOverlap() * Custom(callback), min_similarity=0.2)],
        scores=ONE_LEVEL,
    )
    assert repr(overlapped.stages[0].similarity) == (
        "IoU(buffer=0.0) * HeightOverlap() * Custom(callback)"
    )
    tracker = Tracker(overlapped, fps=30)
    tracker.update(dets([0, 0, 10, 10, 0.9, 0]))
    out = tracker.update(dets([0, 0, 10, 9.5, 0.9, 0]))
    assert out.ids.tolist() == [1]
    assert calls == 2


def test_custom_combines_with_appearance() -> None:
    calls = 0

    def callback(tracks: Any, dets: Any, pairs: npt.NDArray[np.int32]) -> npt.NDArray[np.float32]:
        nonlocal calls
        calls += 1
        return np.ones(len(pairs), dtype=np.float32)

    appearance = Config(
        stages=[Match(similarity=Appearance() * Custom(callback), min_similarity=0.5)],
        scores=ONE_LEVEL,
        appearance=AppearanceMemory(),
    )
    tracker = Tracker(appearance, fps=30)
    vector = np.array([[1.0, 0.0]], dtype=np.float32)
    tracker.update(dets([0, 0, 10, 10, 0.9, 0]), embeddings=vector)
    # Appearance stages consider all pairs; the embedding matches the memory.
    out = tracker.update(dets([100, 100, 110, 110, 0.9, 0]), embeddings=vector)
    assert out.ids.tolist() == [1]
    assert calls == 1


def test_custom_results_with_other_layouts_are_read_in_order() -> None:
    values = np.array([1.0, 1.0], dtype=np.float32)
    odd = np.ndarray((2,), dtype=np.float32, buffer=bytearray(16), strides=(5,))
    odd[:] = values
    misaligned = np.ndarray((2,), dtype=np.float32, buffer=bytearray(values.nbytes + 8), offset=1)
    misaligned[:] = values
    reversed_values = values[::-1].copy()[::-1]
    assert not odd.flags.aligned
    assert not misaligned.flags.aligned
    assert reversed_values.strides[0] < 0
    frame = dets([0, 0, 10, 10, 0.9, 0], [100, 0, 110, 10, 0.9, 0])
    for result in (np.asfortranarray(values), reversed_values, odd, misaligned):

        def callback(tracks: Any, dets: Any, pairs: Any, fixed: np.ndarray = result) -> np.ndarray:
            return fixed

        tracker = Tracker(config(IoU() * Custom(callback)), fps=30)
        tracker.update(frame)
        out = tracker.update(frame)
        assert out.ids.tolist() == [1, 2]


def test_reconfigure_switches_custom_callbacks_and_plain_stages() -> None:
    first_calls = 0
    second_calls = 0

    def first(tracks: Any, dets: Any, pairs: npt.NDArray[np.int32]) -> npt.NDArray[np.float32]:
        nonlocal first_calls
        first_calls += 1
        return np.ones(len(pairs), dtype=np.float32)

    def second(tracks: Any, dets: Any, pairs: npt.NDArray[np.int32]) -> npt.NDArray[np.float32]:
        nonlocal second_calls
        second_calls += 1
        return np.ones(len(pairs), dtype=np.float32)

    tracker = Tracker(config(IoU() * Custom(first)), fps=30)
    frame = dets([0, 0, 10, 10, 0.9, 0])
    tracker.update(frame)
    tracker.update(frame)
    assert first_calls == 1
    assert second_calls == 0

    tracker.reconfigure(config(IoU() * Custom(second)))
    tracker.update(frame)
    assert first_calls == 1
    assert second_calls == 1

    tracker.reconfigure(config(IoU()))
    tracker.update(frame)
    assert first_calls == 1
    assert second_calls == 1

    tracker.reconfigure(config(IoU() * Custom(first)))
    tracker.update(frame)
    assert first_calls == 2
    assert second_calls == 1


def test_views_are_the_stage_subset_and_pair_indices_remap() -> None:
    seen: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def callback(tracks: Any, dets: Any, pairs: npt.NDArray[np.int32]) -> npt.NDArray[np.float32]:
        seen.append((tracks.ids.copy(), dets.boxes.copy(), dets.scores.copy(), pairs.copy()))
        return np.ones(len(pairs), dtype=np.float32).tolist()  # type: ignore[return-value]

    cfg = Config(
        stages=[
            Match(dets="strong", similarity=IoU(), min_similarity=0.2),
            Match(dets="weak", similarity=IoU() * Custom(callback), min_similarity=0.2),
        ],
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.6),
    )
    tracker = Tracker(cfg, fps=30)
    tracker.update(dets([0, 0, 10, 10, 0.9, 0], [100, 100, 110, 110, 0.9, 0]))
    assert seen == []
    # The weak stage sees only the weak detection, as its one selected row.
    out = tracker.update(dets([0, 0, 10, 10, 0.9, 0], [101, 100, 111, 110, 0.3, 0]))
    assert out.ids.tolist() == [1, 2]
    assert len(seen) == 1
    ids, boxes, scores, pairs = seen[0]
    assert ids.tolist() == [2]
    assert boxes.shape == (1, 4)
    assert boxes[0].tolist() == [101.0, 100.0, 111.0, 110.0]
    assert scores.tolist() == [np.float32(0.3)]
    assert pairs.tolist() == [[0, 0]]


def test_custom_rejects_non_callable_and_bare_use() -> None:
    with pytest.raises(ConfigError, match=r"Custom\.fn must be callable"):
        Custom(123)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match=r"needs exactly one IoU, BBSI or Appearance"):
        Match(similarity=Custom(same_lane))


@pytest.mark.parametrize(
    ("mode", "matched"),
    [
        ("shape", "1D array of length"),
        ("length", "1D array of length"),
        ("scalar", "1D array of length"),
        ("nan", "finite and between 0 and 1"),
        ("inf", "finite and between 0 and 1"),
        ("negative", "finite and between 0 and 1"),
        ("above", "finite and between 0 and 1"),
    ],
)
def test_invalid_callback_results_raise_and_leave_state_intact(mode: str, matched: str) -> None:
    mode_box = {"mode": mode}

    def callback(tracks: Any, dets: Any, pairs: npt.NDArray[np.int32]) -> Any:
        k = len(pairs)
        mode = mode_box["mode"]
        if mode == "shape":
            result: Any = np.ones((k, 2), dtype=np.float32)
        elif mode == "length":
            result = np.ones(k + 1, dtype=np.float32)
        elif mode == "scalar":
            result = np.float32(1.0)
        elif mode == "nan":
            result = np.full(k, np.nan, dtype=np.float32)
        elif mode == "inf":
            result = np.full(k, np.inf, dtype=np.float32)
        elif mode == "negative":
            result = np.full(k, -0.1, dtype=np.float32)
        elif mode == "above":
            result = np.full(k, 1.5, dtype=np.float32)
        else:
            result = np.ones(k, dtype=np.float32)
        return result

    tracker = Tracker(config(IoU() * Custom(callback)), fps=30)
    frame = dets([0, 0, 10, 10, 0.9, 0])
    tracker.update(frame)
    stats = tracker.stats
    with pytest.raises(ValueError, match=matched):
        tracker.update(frame)
    assert tracker.stats == stats
    # The timestamp and tracks were rolled back, so the same frame can be retried.
    mode_box["mode"] = "ok"
    out = tracker.update(frame)
    assert out.ids.tolist() == [1]
    assert tracker.stats.frames == 2


def test_callback_exception_propagates_and_leaves_state_intact() -> None:
    def callback(tracks: Any, dets: Any, pairs: npt.NDArray[np.int32]) -> npt.NDArray[np.float32]:
        raise RuntimeError("boom inside callback")

    tracker = Tracker(config(IoU() * Custom(callback)), fps=30)
    frame = dets([0, 0, 10, 10, 0.9, 0])
    tracker.update(frame)
    stats = tracker.stats
    with pytest.raises(RuntimeError, match="boom inside callback"):
        tracker.update(frame)
    assert tracker.stats == stats

    def good(tracks: Any, dets: Any, pairs: npt.NDArray[np.int32]) -> npt.NDArray[np.float32]:
        return np.ones(len(pairs), dtype=np.float32)

    tracker.reconfigure(config(IoU() * Custom(good)))
    out = tracker.update(frame)
    assert out.ids.tolist() == [1]
    assert tracker.stats.frames == 2


def test_custom_config_cannot_be_saved(tmp_path: Path) -> None:
    cfg = config(IoU() * Custom(same_lane))
    message = r"Config with Custom\(\.\.\.\) cannot be saved to dict/TOML/JSON"
    with pytest.raises(ConfigError, match=message):
        cfg.to_dict()
    with pytest.raises(ConfigError, match=message):
        cfg.save(tmp_path / "custom.toml")
    assert not (tmp_path / "custom.toml").exists()
    with pytest.raises(ConfigError, match=message):
        cfg.save(tmp_path / "custom.json")
    assert not (tmp_path / "custom.json").exists()
    with pytest.raises(ConfigError, match=message):
        _saving.to_dict(cfg)
    with pytest.raises(ConfigError, match=message):
        _state.encode_metadata(
            cfg,
            fps=30,
            invalid="raise",
            on_bad_time="raise",
            include=(),
            image_size=None,
            preset=None,
            preset_options=None,
        )
    tracker = Tracker(cfg, fps=30)
    with pytest.raises(ConfigError, match=message):
        tracker.to_state()
    with pytest.raises(ConfigError, match=message):
        tracker.save_state(tmp_path / "tracker.state")
    assert not (tmp_path / "tracker.state").exists()


def test_explain_shows_the_callback_name_or_repr() -> None:
    cfg = config(IoU() * Custom(same_lane))
    text = Tracker(cfg).explain()
    assert "similarity            IoU(buffer=0.0) * Custom(same_lane)" in text

    partial = functools.partial(same_lane)
    assert repr(Custom(partial)) == f"Custom({partial!r})"
    text = Tracker(config(IoU() * Custom(partial))).explain()
    assert f"Custom({partial!r})" in text


def test_custom_exported() -> None:
    assert tracky.Custom is Custom
    assert "Custom" in tracky.__all__
