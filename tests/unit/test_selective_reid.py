"""Selective ReID: config, API, selection rules, rollback, state and reference parity."""

# The tests pass deliberately wrong values to the typed API.
# ruff: noqa: ANN401

import math
from typing import Any

import numpy as np
import pytest

from reference.tracker import ReferenceEngine
from tracky import (
    AppearanceFloor,
    AppearanceMemory,
    Config,
    ConfigError,
    Custom,
    IoU,
    Match,
    Stats,
    StreamPool,
    Tracker,
    _saving,
    presets,
)
from tracky.tracker import _engine_arguments

IMAGE = np.zeros((8, 8, 3), dtype=np.uint8)
LOOK = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def dets(*rows: list[float]) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def oriented_dets(*rows: list[float]) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 7)


def box(x: float, score: float = 0.9) -> list[float]:
    return [x, 0.0, x + 10.0, 10.0, score, 0.0]


class Recorder:
    """A fake embedder that records the boxes it gets and returns one look per box."""

    def __init__(self, look: Any = LOOK) -> None:
        """Start with no calls, returning ``look`` per box."""
        self.look = np.asarray(look, dtype=np.float32)
        self.calls: list[np.ndarray] = []
        self.error: BaseException | None = None
        self.rows_offset = 0
        self.one_dimensional = False

    def __call__(self, image: Any, boxes: Any) -> np.ndarray:
        """Record the boxes and return one look per box."""
        assert isinstance(boxes, np.ndarray)
        assert boxes.dtype == np.float32
        assert boxes.flags.c_contiguous
        assert boxes.ndim == 2
        assert boxes.shape[1] == 4
        self.calls.append(boxes.copy())
        if self.error is not None:
            raise self.error
        if self.one_dimensional:
            return np.ones(len(boxes), dtype=np.float32)
        return np.tile(self.look, (len(boxes) + self.rows_offset, 1))

    @property
    def count(self) -> int:
        """Number of calls."""
        return len(self.calls)

    @property
    def total_boxes(self) -> int:
        """Total boxes passed over all calls."""
        return sum(len(call) for call in self.calls)


def reference_for(config: Config) -> ReferenceEngine:
    """A `ReferenceEngine` with the same plan as ``config``."""
    args = _engine_arguments(config, (), "raise", "raise", image_size=None, meta=b"")
    args.pop("meta")
    args.pop("geometry")
    args["geometry"] = "oriented" if config.geometry == "oriented" else "axis_aligned"
    return ReferenceEngine(**args)


def test_refresh_seconds_config_and_preset_validation() -> None:
    assert AppearanceMemory().refresh_s == 1.0
    for value, message in [
        (-0.1, "at least 0"),
        (float("nan"), "must be finite"),
        (float("inf"), "must be finite"),
    ]:
        with pytest.raises(ConfigError, match=message):
            AppearanceMemory(refresh_s=value)
    with pytest.raises(ConfigError, match="appearance_refresh_s must be at least 0"):
        Tracker("botsort", appearance=True, appearance_refresh_s=-1.0)
    with pytest.raises(
        ConfigError, match=r"appearance_refresh_s \(0.5\) needs botsort\(appearance=True\)"
    ):
        presets.botsort(appearance_refresh_s=0.5)
    with pytest.raises(
        ConfigError,
        match=r"appearance_refresh_s \(0.5\) needs tracky\(appearance=True\) or "
        r"tracky\(reid=True\)",
    ):
        presets.tracky(appearance_refresh_s=0.5)
    # Allowed with tracky(reid=True), like appearance_keep.
    assert presets.tracky(reid=True, appearance_refresh_s=0.5).appearance.refresh_s == 0.5
    assert presets.tracky(appearance=True, appearance_refresh_s=0.5).appearance.refresh_s == 0.5
    for config in [
        presets.botsort(appearance=True),
        presets.tracky(reid=True),
        presets.deepocsort(),
        presets.hybridsort(appearance=True),
        presets.boosttrack(appearance=True),
        presets.tracktrack(appearance=True),
    ]:
        assert config.appearance.refresh_s == 1.0


def test_schema_three_configs_load_with_the_default_refresh() -> None:
    data = presets.botsort(appearance=True).to_dict()
    assert _saving.SCHEMA == 4
    data["schema"] = 3
    del data["appearance"]["refresh_s"]
    loaded = Config.from_dict(data)
    assert loaded == presets.botsort(appearance=True)
    assert loaded.appearance.refresh_s == 1.0
    assert loaded.to_dict()["schema"] == 4
    assert loaded.to_dict()["appearance"]["refresh_s"] == 1.0


def test_update_api_errors() -> None:
    recorder = Recorder()
    with pytest.raises(ValueError, match="does not use appearance"):
        Tracker("bytetrack", fps=30).update(dets(box(0.0)), image=IMAGE, embedder=recorder)
    subject = Tracker("botsort", fps=30, appearance=True)
    with pytest.raises(ValueError, match=r"embedder= needs image="):
        subject.update(dets(box(0.0)), embedder=recorder)
    with pytest.raises(ValueError, match=r"image= needs embedder="):
        subject.update(dets(box(0.0)), image=IMAGE)
    with pytest.raises(ValueError, match=r"pass either embeddings= or embedder="):
        subject.update(dets(box(0.0)), image=IMAGE, embeddings=np.ones((1, 4)), embedder=recorder)
    with pytest.raises(ValueError, match="embedder must be callable"):
        subject.update(dets(box(0.0)), image=IMAGE, embedder=4)
    assert subject.stats.frames == 0
    assert recorder.count == 0


def test_error_rolls_back_the_whole_frame_and_preserves_python_exceptions() -> None:
    subject = Tracker("botsort", appearance=True, appearance_refresh_s=0.0)
    recorder = Recorder()
    subject.update(dets(box(0.0)), timestamp=0.0, image=IMAGE, embedder=recorder)
    saved_state = subject.to_state()
    saved_stats = subject.stats
    assert saved_stats.embedder_calls == 1
    assert saved_stats.embedded_boxes == 1
    assert subject._engine._last_embedded() == [0.0]  # type: ignore[attr-defined]

    recorder.error = LookupError("boom")
    with pytest.raises(LookupError, match="boom"):
        subject.update(dets(box(0.0)), timestamp=0.1, image=IMAGE, embedder=recorder)
    assert subject.to_state() == saved_state
    assert subject.stats == saved_stats
    assert subject._engine._last_embedded() == [0.0]  # type: ignore[attr-defined]

    recorder.error = None
    recorder.look = np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match="finite numbers"):
        subject.update(dets(box(0.0)), timestamp=0.1, image=IMAGE, embedder=recorder)
    assert subject.to_state() == saved_state

    recorder.look = np.zeros(0, dtype=np.float32)
    with pytest.raises(ValueError, match="between 1 and 8192 numbers per row"):
        subject.update(dets(box(0.0)), timestamp=0.1, image=IMAGE, embedder=recorder)
    assert subject.to_state() == saved_state

    recorder.look = LOOK
    recorder.rows_offset = 1
    with pytest.raises(ValueError, match="one row per detection"):
        subject.update(dets(box(0.0)), timestamp=0.1, image=IMAGE, embedder=recorder)
    assert subject.to_state() == saved_state

    recorder.rows_offset = 0
    recorder.look = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match="keep the width of the first frame"):
        subject.update(dets(box(0.0)), timestamp=0.1, image=IMAGE, embedder=recorder)
    assert subject.to_state() == saved_state

    recorder.look = LOOK
    recorder.one_dimensional = True
    with pytest.raises(ValueError, match=r"embedder must return \[K, D\]"):
        subject.update(dets(box(0.0)), timestamp=0.1, image=IMAGE, embedder=recorder)
    assert subject.to_state() == saved_state
    assert subject.stats == saved_stats


def test_embedder_result_in_fortran_order_keeps_its_rows() -> None:
    look = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    frame = dets(box(0.0), box(100.0))
    for result in (look, np.asfortranarray(look)):
        subject = Tracker("botsort", fps=30, appearance=True, confirm_hits=1)
        subject.update(frame, image=IMAGE, embedder=lambda image, boxes, result=result: result)
        assert [vector.tolist() for _, vector in subject._engine._memory()] == [  # type: ignore[attr-defined]
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]


def test_embedder_results_with_other_layouts_keep_their_rows() -> None:
    base = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    odd = np.ndarray(base.shape, dtype=np.float32, buffer=bytearray(128), strides=(15, 5))
    odd[:] = base
    misaligned = np.ndarray(
        base.shape, dtype=np.float32, buffer=bytearray(base.nbytes + 8), offset=1
    )
    misaligned[:] = base
    reversed_rows = base[::-1].copy()[::-1]
    assert not odd.flags.aligned
    assert not misaligned.flags.aligned
    assert reversed_rows.strides[0] < 0
    frame = dets(box(0.0), box(100.0))
    for result in (odd, misaligned, reversed_rows):
        subject = Tracker("botsort", fps=30, appearance=True, confirm_hits=1)
        subject.update(frame, image=IMAGE, embedder=lambda image, boxes, result=result: result)
        assert [vector.tolist() for _, vector in subject._engine._memory()] == [  # type: ignore[attr-defined]
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]


def custom_selective_config(callback: Any) -> Config:
    return Config(
        stages=[
            Match(
                dets="any",
                similarity=IoU() * Custom(callback),
                prefer=[AppearanceFloor()],
            )
        ],
        appearance=AppearanceMemory(refresh_s=0.0),
    )


def test_selective_reid_runs_custom_similarity_callback() -> None:
    calls = 0

    def callback(tracks: Any, dets: Any, pairs: Any) -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.ones(len(pairs), dtype=np.float32)

    tracker = Tracker(custom_selective_config(callback), fps=30)
    recorder = Recorder()
    frame = dets(box(0.0))
    assert tracker.update(frame, image=IMAGE, embedder=recorder).ids.tolist() == [1]
    assert tracker.update(frame, image=IMAGE, embedder=recorder).ids.tolist() == [1]
    assert calls == 1
    assert recorder.count == 2


def test_selective_reid_with_custom_propagates_errors_and_rolls_back() -> None:
    custom_error: BaseException | None = None

    def callback(tracks: Any, dets: Any, pairs: Any) -> np.ndarray:
        if custom_error is not None:
            raise custom_error
        return np.ones(len(pairs), dtype=np.float32)

    tracker = Tracker(custom_selective_config(callback), fps=30)
    recorder = Recorder()
    frame = dets(box(0.0))
    tracker.update(frame, image=IMAGE, embedder=recorder)
    saved_state = tracker._engine._save_state()  # type: ignore[attr-defined]
    saved_stats = tracker.stats

    custom_error = LookupError("custom boom")
    with pytest.raises(LookupError, match="custom boom"):
        tracker.update(frame, image=IMAGE, embedder=recorder)
    assert tracker._engine._save_state() == saved_state  # type: ignore[attr-defined]
    assert tracker.stats == saved_stats

    custom_error = None
    recorder.error = RuntimeError("embedder boom")
    with pytest.raises(RuntimeError, match="embedder boom"):
        tracker.update(frame, image=IMAGE, embedder=recorder)
    assert tracker._engine._save_state() == saved_state  # type: ignore[attr-defined]
    assert tracker.stats == saved_stats

    recorder.error = None
    assert tracker.update(frame, image=IMAGE, embedder=recorder).ids.tolist() == [1]


def test_callback_overflow_is_preserved_and_rolls_back() -> None:
    tracker = Tracker("botsort", fps=30, appearance=True, appearance_refresh_s=0.0)
    recorder = Recorder()
    frame = dets(box(0.0))
    tracker.update(frame, image=IMAGE, embedder=recorder)
    saved_state = tracker.to_state()
    saved_stats = tracker.stats

    def fail(image: Any, boxes: Any) -> np.ndarray:
        raise OverflowError("model overflow")

    with pytest.raises(OverflowError, match="model overflow"):
        tracker.update(frame, image=IMAGE, embedder=fail)
    assert tracker.to_state() == saved_state
    assert tracker.stats == saved_stats

    def fail_custom(tracks: Any, dets: Any, pairs: Any) -> np.ndarray:
        raise OverflowError("custom overflow")

    custom = Tracker(custom_selective_config(fail_custom), fps=30)
    custom.update(frame, image=IMAGE, embedder=Recorder())
    custom_state = custom._engine._save_state()  # type: ignore[attr-defined]
    custom_stats = custom.stats
    with pytest.raises(OverflowError, match="custom overflow"):
        custom.update(frame, image=IMAGE, embedder=Recorder())
    assert custom._engine._save_state() == custom_state  # type: ignore[attr-defined]
    assert custom.stats == custom_stats


def test_uncrowded_fresh_track_skips_embedding_until_refresh() -> None:
    subject = Tracker("botsort", appearance=True, appearance_refresh_s=1.0)
    recorder = Recorder()
    rows = dets(box(0.0))

    subject.update(rows, timestamp=0.0, image=IMAGE, embedder=recorder)
    assert recorder.count == 1
    assert recorder.calls[0].shape == (1, 4)

    # Within refresh_s: no call.
    for timestamp in (0.1, 0.5, 1.0):
        subject.update(rows, timestamp=timestamp, image=IMAGE, embedder=recorder)
    assert recorder.count == 1
    assert subject._engine._last_embedded() == [0.0]  # type: ignore[attr-defined]

    # Strictly after refresh_s: one call refreshes the track.
    subject.update(rows, timestamp=1.01, image=IMAGE, embedder=recorder)
    assert recorder.count == 2
    assert subject._engine._last_embedded() == [1.01]  # type: ignore[attr-defined]
    assert subject.stats.embedder_calls == 2
    assert subject.stats.embedded_boxes == 2


def test_ambiguity_by_detections_or_by_tracks_embeds() -> None:
    subject = Tracker("botsort", appearance=True, appearance_refresh_s=1.0)
    recorder = Recorder()
    subject.update(dets(box(0.0)), timestamp=0.0, image=IMAGE, embedder=recorder)
    assert recorder.count == 1

    # Two strong detections overlap one track: both are embedded.
    subject.update(dets(box(0.0), box(0.5)), timestamp=0.1, image=IMAGE, embedder=recorder)
    assert recorder.count == 2
    assert recorder.calls[1].shape == (2, 4)
    assert subject.stats.embedded_boxes == 3

    # Two tracks, one wide detection overlaps both.
    other = Tracker("botsort", appearance=True, appearance_refresh_s=1.0)
    other_recorder = Recorder()
    other.update(dets(box(0.0), box(100.0)), timestamp=0.0, image=IMAGE, embedder=other_recorder)
    assert other_recorder.count == 1
    wide = np.array([[0.0, 0.0, 110.0, 10.0, 0.9, 0.0]], dtype=np.float32)
    other.update(wide, timestamp=0.1, image=IMAGE, embedder=other_recorder)
    assert other_recorder.count == 2
    assert other_recorder.calls[1].shape == (1, 4)


def test_no_overlap_uses_new_track_level_and_appearance_stage() -> None:
    subject = Tracker("botsort", appearance=True, appearance_refresh_s=1.0)
    recorder = Recorder()
    far = dets(box(500.0, score=0.65))  # strong (0.6) but below new_track (0.7)
    subject.update(far, timestamp=0.0, image=IMAGE, embedder=recorder)
    assert recorder.count == 0
    subject.update(dets(box(500.0, score=0.9)), timestamp=0.1, image=IMAGE, embedder=recorder)
    assert recorder.count == 1

    # With an Appearance stage for lost tracks, a lost track forces embedding of a far
    # strong detection even below new_track.
    reid = Tracker(presets.tracky(reid=True, appearance_refresh_s=1.0, confirm_hits=1))
    reid_recorder = Recorder()
    reid.update(dets(box(0.0)), timestamp=0.0, image=IMAGE, embedder=reid_recorder)
    assert reid_recorder.count == 1
    # No lost track yet: the far detection is not embedded.
    reid.update(far, timestamp=0.1, image=IMAGE, embedder=reid_recorder)
    assert reid_recorder.count == 1
    # An empty frame makes track 1 lost.
    reid.update(dets(), timestamp=0.15, image=IMAGE, embedder=reid_recorder)
    # Now the Appearance stage can match.
    reid.update(far, timestamp=0.2, image=IMAGE, embedder=reid_recorder)
    assert reid_recorder.count == 2
    assert reid_recorder.calls[1].shape == (1, 4)


def test_weak_and_empty_frames_never_embed() -> None:
    subject = Tracker("botsort", appearance=True, appearance_refresh_s=0.0)
    recorder = Recorder()
    subject.update(dets(box(0.0, score=0.3)), timestamp=0.0, image=IMAGE, embedder=recorder)
    subject.update(dets(), timestamp=0.1, image=IMAGE, embedder=recorder)
    assert recorder.count == 0
    assert subject.stats.embedder_calls == 0
    assert subject.stats.embedded_boxes == 0


def test_lost_or_memoryless_track_embeds() -> None:
    subject = Tracker("botsort", appearance=True, appearance_refresh_s=1.0)
    recorder = Recorder()
    subject.update(dets(box(0.0)), timestamp=0.0, image=IMAGE, embedder=recorder)
    # Empty frame: track becomes lost, the next overlapping detection is embedded again
    # even though its memory is fresh.
    subject.update(dets(), timestamp=0.1, image=IMAGE, embedder=recorder)
    subject.update(dets(box(0.0)), timestamp=0.2, image=IMAGE, embedder=recorder)
    assert recorder.count == 2
    assert subject.stats.embedded_boxes == 2

    # A zero embedding leaves no memory, so the next detection is embedded again.
    zero = Tracker("botsort", appearance=True, appearance_refresh_s=1.0)
    zero_recorder = Recorder(look=[0.0, 0.0, 0.0, 0.0])
    zero.update(dets(box(0.0)), timestamp=0.0, image=IMAGE, embedder=zero_recorder)
    assert zero._engine._memory()[0][1] is None  # type: ignore[attr-defined]
    zero.update(dets(box(0.0)), timestamp=0.1, image=IMAGE, embedder=zero_recorder)
    assert zero_recorder.count == 2


def test_refused_mix_does_not_refresh_last_embedded() -> None:
    config = presets.botsort(appearance=True, appearance_keep=0.5, appearance_refresh_s=0.0)
    subject = Tracker(config)
    recorder = Recorder()
    rows = dets(box(0.0))
    subject.update(rows, timestamp=0.0, image=IMAGE, embedder=recorder)
    assert subject._engine._last_embedded() == [0.0]  # type: ignore[attr-defined]
    # The opposite look cancels the memory at keep 0.5, so the mix is refused.
    recorder.look = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    subject.update(rows, timestamp=0.1, image=IMAGE, embedder=recorder)
    assert subject._engine._last_embedded() == [0.0]  # type: ignore[attr-defined]
    # A successful mix refreshes it.
    recorder.look = LOOK
    subject.update(rows, timestamp=0.2, image=IMAGE, embedder=recorder)
    assert subject._engine._last_embedded() == [0.2]  # type: ignore[attr-defined]
    assert recorder.count == 3


def test_camera_moves_tracks_before_selection() -> None:
    subject = Tracker("botsort", appearance=True, appearance_refresh_s=1.0)
    recorder = Recorder()
    subject.update(dets(box(0.0)), timestamp=0.0, image=IMAGE, embedder=recorder)
    assert recorder.count == 1
    camera = [[1.0, 0.0, 100.0], [0.0, 1.0, 0.0]]
    subject.update(dets(box(100.0)), timestamp=0.1, camera=camera, image=IMAGE, embedder=recorder)
    # The camera moves the track onto the detection before selection: overlap 1, fresh.
    assert recorder.count == 1

    # A twin without the camera sees no overlap and embeds the detection.
    twin = Tracker("botsort", appearance=True, appearance_refresh_s=1.0)
    twin_recorder = Recorder()
    twin.update(dets(box(0.0)), timestamp=0.0, image=IMAGE, embedder=twin_recorder)
    twin.update(dets(box(100.0)), timestamp=0.1, image=IMAGE, embedder=twin_recorder)
    assert twin_recorder.count == 2


def test_invalid_drop_row_mapping() -> None:
    subject = Tracker("botsort", appearance=True, invalid="drop", appearance_refresh_s=0.0)
    recorder = Recorder()
    rows = dets([float("nan"), 0.0, 10.0, 10.0, 0.9, 0.0], box(0.0))
    recorder.look = np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match=r"in row 1"):
        subject.update(rows, timestamp=0.0, image=IMAGE, embedder=recorder)
    # Only the valid row was passed to the embedder, and the error names input row 1.
    assert recorder.count == 1
    assert recorder.calls[0].shape == (1, 4)
    assert subject.stats.frames == 0


def test_bad_time_skip_never_calls_the_embedder() -> None:
    subject = Tracker(
        "botsort",
        appearance=True,
        appearance_refresh_s=0.0,
        on_bad_time="skip",
    )
    recorder = Recorder()
    rows = dets(box(0.0))
    subject.update(rows, timestamp=1.0, image=IMAGE, embedder=recorder)
    assert recorder.count == 1
    out = subject.update(rows, timestamp=1.0, image=IMAGE, embedder=recorder)
    assert len(out) == 0
    assert recorder.count == 1
    assert subject.stats.skipped_frames == 1
    assert subject.stats.frames == 1
    assert subject.stats.embedder_calls == 1


def test_oriented_aabb_boxes() -> None:
    subject = Tracker("botsort", appearance=True, geometry="oriented", appearance_refresh_s=1.0)
    recorder = Recorder()
    angle = math.pi / 4
    row = [50.0, 50.0, 100.0, 10.0, angle, 0.9, 0.0]
    subject.update(oriented_dets(row), timestamp=0.0, image=IMAGE, embedder=recorder)
    assert recorder.count == 1
    half_x = 0.5 * (100.0 * abs(math.cos(angle)) + 10.0 * abs(math.sin(angle)))
    half_y = 0.5 * (100.0 * abs(math.sin(angle)) + 10.0 * abs(math.cos(angle)))
    expected = [50.0 - half_x, 50.0 - half_y, 50.0 + half_x, 50.0 + half_y]
    assert np.allclose(recorder.calls[0][0], expected, atol=1e-4)

    # This box is in the AABB corner but does not overlap the rotated box. It overlaps
    # the cached AABB of one fresh track with memory, so it is not embedded.
    corner = [15.0, 85.0, 2.0, 2.0, 0.0, 0.9, 0.0]
    subject.update(oriented_dets(corner), timestamp=0.1, image=IMAGE, embedder=recorder)
    assert recorder.count == 1
    assert subject.stats.embedded_boxes == 1


def test_state_round_trip_mid_refresh() -> None:
    subject = Tracker(presets.tracky(reid=True, appearance_refresh_s=1.0))
    recorder = Recorder()
    rows = dets(box(0.0))
    subject.update(rows, timestamp=0.5, image=IMAGE, embedder=recorder)
    assert recorder.count == 1
    data = subject.to_state()
    restored = Tracker.from_state(data)
    assert restored.to_state() == data
    assert restored.stats == subject.stats
    assert restored._engine._last_embedded() == [0.5]  # type: ignore[attr-defined]

    after = Recorder()
    # 0.5 s later: still fresh, so no call after the restore.
    restored.update(rows, timestamp=1.0, image=IMAGE, embedder=after)
    assert after.count == 0
    # 1.1 s after the stored embedding: refreshed.
    restored.update(rows, timestamp=1.6, image=IMAGE, embedder=after)
    assert after.count == 1
    assert restored.stats.embedder_calls == 2
    assert restored.stats.embedded_boxes == 2


def test_stats_expose_embedder_counters() -> None:
    subject = Tracker("botsort", fps=30, appearance=True, appearance_refresh_s=1.0)
    recorder = Recorder()
    assert len(tuple(subject._engine.stats())) == 9  # type: ignore[attr-defined]
    assert subject.stats == Stats(0, 0, 0, 0, 0, 0, 0, 0, 0)
    subject.update(dets(box(0.0)), image=IMAGE, embedder=recorder)
    assert subject.stats.embedder_calls == 1
    assert subject.stats.embedded_boxes == 1
    # reset keeps the counters, as it keeps the other stats.
    subject.reset()
    assert subject.stats.embedder_calls == 1
    assert subject.stats.embedded_boxes == 1


def test_stream_pool_accepts_image_and_embedder() -> None:
    recorder = Recorder()
    with StreamPool(
        "botsort", fps=30, appearance=True, appearance_refresh_s=1.0, confirm_hits=1
    ) as pool:
        pool.add("cam")
        future = pool.submit("cam", dets(box(0.0)), image=IMAGE, embedder=recorder)
        out = future.result()
        assert out.ids.tolist() == [1]
        assert pool.tracker("cam").stats.embedder_calls == 1
        out = pool.update("cam", dets(box(0.0)), image=IMAGE, embedder=recorder)
        assert out.ids.tolist() == [1]
    assert recorder.count == 1


def test_native_matches_reference() -> None:
    config = presets.tracky(reid=True, appearance_refresh_s=1.0)
    native = Tracker(config)
    reference = reference_for(config)
    looks = np.eye(4, dtype=np.float32)[:3]
    lookup: dict[tuple[float, ...], np.ndarray] = {}

    class LookupEmbedder:
        """Returns each box's look from `lookup`, and counts calls."""

        def __init__(self) -> None:
            self.count = 0

        def __call__(self, image: Any, boxes: Any) -> np.ndarray:
            self.count += 1
            return np.array([lookup[tuple(row.tolist())] for row in boxes], dtype=np.float32)

    native_embedder = LookupEmbedder()
    reference_embedder = LookupEmbedder()
    objects = [
        (60.0, 100.0, 40.0, 80.0, 0.8, 0.0, 0),
        (300.0, 140.0, 40.0, 80.0, -0.5, 0.5, 1),
        (540.0, 180.0, 40.0, 80.0, 0.2, -0.4, 2),
    ]
    for frame in range(45):
        timestamp = frame / 30.0
        rows: list[list[float]] = []
        lookup.clear()
        for index, (x0, y0, width, height, vx, vy, owner) in enumerate(objects):
            if frame in range(18, 23) and index == 1:
                continue
            if frame in (30, 31):
                continue  # lost tracks for reid
            x = x0 + vx * frame
            y = y0 + vy * frame
            score = 0.3 if index == 2 and frame % 9 == 0 else 0.95
            row = [x, y, x + width, y + height, score, float(index)]
            rows.append(row)
            lookup[tuple(np.asarray(row[:4], dtype=np.float32).tolist())] = looks[owner]
        frame_dets = dets(*rows) if rows else dets()
        out_n = native.update(
            frame_dets, timestamp=timestamp, image=IMAGE, embedder=native_embedder
        )
        out_r = reference.update(frame_dets, timestamp, image=IMAGE, embedder=reference_embedder)
        assert np.array_equal(out_n.ids, out_r[0]), frame
        assert np.allclose(out_n.boxes, out_r[1], atol=1e-2, rtol=0), frame
        assert np.array_equal(out_n.scores, out_r[2]), frame
        assert np.array_equal(out_n.class_ids, out_r[3]), frame
        assert np.array_equal(out_n.det_index, out_r[4]), frame
        assert np.array_equal(out_n.states, out_r[5]), frame
        assert np.allclose(out_n.age_s, out_r[6], atol=1e-5, rtol=0), frame
        assert np.allclose(out_n.unseen_s, out_r[7], atol=1e-5, rtol=0), frame
        assert native.stats == Stats(*reference.stats()), frame
        assert native_embedder.count == native.stats.embedder_calls
        assert reference_embedder.count == reference.stats()[7]
        assert native._engine._last_embedded() == pytest.approx(  # type: ignore[attr-defined]
            [track.last_embedded for track in reference.tracks]
        )


@pytest.mark.parametrize("refresh_s", [0.0, 0.1, 1.0])
def test_native_matches_reference_for_several_refresh_values(refresh_s: float) -> None:
    """Seeded random frames and misses agree across refresh settings."""
    config = presets.tracky(reid=True, appearance_refresh_s=refresh_s)
    native = Tracker(config)
    reference = reference_for(config)
    rng = np.random.default_rng(int(refresh_s * 100) + 7)
    looks = [np.array([1.0, 0.0, 0.0, 0.0], np.float32), np.array([0.0, 1.0, 0.0, 0.0], np.float32)]
    lookup: dict[tuple[float, ...], np.ndarray] = {}

    def embedder(image: Any, boxes: Any) -> np.ndarray:
        return np.array([lookup[tuple(row.tolist())] for row in boxes], dtype=np.float32)

    for frame in range(30):
        timestamp = frame / 10.0
        rows: list[list[float]] = []
        lookup.clear()
        for owner, (x, y) in enumerate([(50.0 + 0.5 * frame, 80.0), (200.0 - 0.3 * frame, 120.0)]):
            if rng.random() < 0.15:
                continue
            row = [x, y, x + 40.0, y + 80.0, 0.9, 0.0]
            rows.append(row)
            lookup[tuple(np.asarray(row[:4], dtype=np.float32).tolist())] = looks[owner]
        frame_dets = dets(*rows) if rows else dets()
        out_n = native.update(frame_dets, timestamp=timestamp, image=IMAGE, embedder=embedder)
        out_r = reference.update(frame_dets, timestamp, image=IMAGE, embedder=embedder)
        assert np.array_equal(out_n.ids, out_r[0])
        assert np.array_equal(out_n.det_index, out_r[4])
        assert native.stats == Stats(*reference.stats())
        assert native._engine._last_embedded() == pytest.approx(  # type: ignore[attr-defined]
            [track.last_embedded for track in reference.tracks]
        )
