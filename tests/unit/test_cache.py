"""Caching detections, embeddings, cameras and ground truth."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import tracky
from tracky import Tracker
from tracky.cache import (
    CachedFrame,
    CacheWriter,
    SequenceCache,
    load_cache,
    save_cache,
)

FRAME_FIELDS = (
    "ids",
    "boxes",
    "scores",
    "class_ids",
    "det_index",
    "states",
    "age_s",
    "unseen_s",
)

AXIS_FRAMES = [
    np.array(
        [[0, 0, 10, 10, 0.9, 0], [20, 20, 40, 60, 0.8, 1]],
        dtype=np.float32,
    ),
    np.zeros((0, 6), dtype=np.float32),
    np.array([[1, 1, 12, 12, 0.95, 0]], dtype=np.float32),
]
AXIS_EMBEDDINGS = [
    np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32),
    np.zeros((0, 4), dtype=np.float32),
    np.array([[0, 0, 1, 0]], dtype=np.float32),
]
AXIS_GT_IDS = [
    np.array([1, 2], dtype=np.int64),
    np.array([], dtype=np.int64),
    np.array([1], dtype=np.int64),
]
AXIS_GT_BOXES = [
    np.array([[0, 0, 10, 10], [20, 20, 40, 60]], dtype=np.float32),
    np.zeros((0, 4), dtype=np.float32),
    np.array([[1, 1, 12, 12]], dtype=np.float32),
]
AXIS_TIMESTAMPS = [0.0, 1 / 30, 2 / 30]
AXIS_CAMERAS: list[np.ndarray | None] = [
    np.array([[1, 0, 2], [0, 1, 3]], dtype=np.float64),
    None,
    np.array([[2, 0, 0], [0, 2, 0]], dtype=np.float64),
]


def axis_writer() -> CacheWriter:
    writer = CacheWriter(
        geometry="axis_aligned",
        fps=None,
        image_size=(1280, 720),
        metadata={"video": "clip", "nested": {"ok": True}},
    )
    for index in range(len(AXIS_FRAMES)):
        writer.append(
            AXIS_FRAMES[index],
            timestamp=AXIS_TIMESTAMPS[index],
            camera=AXIS_CAMERAS[index],
            embeddings=AXIS_EMBEDDINGS[index],
            gt_ids=AXIS_GT_IDS[index],
            gt_boxes=AXIS_GT_BOXES[index],
        )
    return writer


def oriented_writer() -> CacheWriter:
    writer = CacheWriter(geometry="oriented", metadata={"kind": "oriented"})
    writer.append(
        np.array(
            [[10, 20, 30, 40, 0.25, 0.9, 0], [50, 60, 70, 80, -0.5, 0.7, 1]],
            dtype=np.float32,
        ),
        embeddings=np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]], dtype=np.float32),
        gt_ids=np.array([4, 5], dtype=np.int64),
        gt_boxes=np.array([[10, 20, 30, 40, 0.25], [50, 60, 70, 80, -0.5]], dtype=np.float32),
    )
    writer.append(
        np.zeros((0, 7), dtype=np.float32),
        embeddings=np.zeros((0, 3), dtype=np.float32),
        gt_ids=np.array([], dtype=np.int64),
        gt_boxes=np.zeros((0, 5), dtype=np.float32),
    )
    return writer


def check_frames_bit_exact(left: SequenceCache, right: SequenceCache) -> None:
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
        assert a.detections.dtype == np.float32
        assert np.array_equal(a.detections, b.detections)
        assert a.detections.tobytes() == b.detections.tobytes()
        assert a.timestamp == b.timestamp
        for name in ("camera", "embeddings", "gt_ids", "gt_boxes"):
            first = getattr(a, name)
            second = getattr(b, name)
            if first is None:
                assert second is None, name
            else:
                assert second is not None, name
                assert np.array_equal(first, second), name
                assert first.tobytes() == second.tobytes(), name


def rewrite_npz(path: Path, changes: dict[str, np.ndarray[Any, Any]]) -> None:
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    arrays.update(changes)
    with path.open("wb") as handle:
        np.savez(handle, **arrays)


def test_module_is_exported() -> None:
    assert tracky.cache is not None
    assert "cache" in tracky.__all__
    assert {"CacheWriter", "CachedFrame", "SequenceCache", "load_cache", "save_cache"} <= set(
        tracky.cache.__all__
    )


def test_cached_frame_is_frozen_and_has_the_documented_fields() -> None:
    frame = CachedFrame(
        detections=np.zeros((0, 6), dtype=np.float32),
        timestamp=None,
        camera=None,
        embeddings=None,
        gt_ids=None,
        gt_boxes=None,
    )
    assert frame.timestamp is None
    with pytest.raises(AttributeError):
        frame.timestamp = 1.0  # type: ignore[misc]


@pytest.mark.parametrize("compressed", [False, True], ids=["uncompressed", "compressed"])
def test_axis_aligned_round_trip_is_bit_exact(tmp_path: Path, compressed: bool) -> None:
    cache = axis_writer().build()
    assert len(cache) == 3
    assert cache.geometry == "axis_aligned"
    assert cache.fps is None
    assert cache.image_size == (1280, 720)
    assert cache.embedding_dim == 4
    assert cache.has_timestamps
    assert cache.has_cameras
    assert cache.has_embeddings
    assert cache.has_gt
    assert cache.metadata == {"video": "clip", "nested": {"ok": True}}
    assert np.array_equal(cache[-1].detections, AXIS_FRAMES[-1])

    path = tmp_path / f"axis-{compressed}.npz"
    cache.save(path, compressed=compressed)
    loaded = load_cache(path)
    assert loaded.geometry == cache.geometry
    assert loaded.fps == cache.fps
    assert loaded.image_size == cache.image_size
    assert loaded.embedding_dim == cache.embedding_dim
    assert loaded.has_timestamps == cache.has_timestamps
    assert loaded.has_cameras == cache.has_cameras
    assert loaded.has_embeddings == cache.has_embeddings
    assert loaded.has_gt == cache.has_gt
    assert loaded.metadata == cache.metadata
    check_frames_bit_exact(cache, loaded)

    frames = list(loaded)
    assert len(frames) == 3
    assert frames[1].detections.shape == (0, 6)
    assert frames[1].camera is None
    assert frames[0].timestamp == 0.0
    assert frames[0].camera is not None
    assert frames[0].camera.shape == (2, 3)
    assert frames[0].embeddings is not None
    assert frames[0].embeddings.shape == (2, 4)
    assert frames[2].gt_ids is not None
    assert frames[2].gt_ids.tolist() == [1]


def test_the_saved_file_is_plain_numpy_with_metadata(tmp_path: Path) -> None:
    path = tmp_path / "raw.npz"
    axis_writer().save(path)
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {
            "format_version",
            "meta",
            "det_offsets",
            "detections",
            "timestamps",
            "cameras",
            "camera_present",
            "embeddings",
            "gt_offsets",
            "gt_ids",
            "gt_boxes",
        }
        assert data["format_version"].dtype == np.int64
        assert data["format_version"].shape == ()
        assert int(data["format_version"]) == 1
        assert data["det_offsets"].dtype == np.int64
        assert data["det_offsets"].tolist() == [0, 2, 2, 3]
        assert data["detections"].dtype == np.float32
        assert data["detections"].shape == (3, 6)
        assert data["timestamps"].dtype == np.float64
        assert data["cameras"].dtype == np.float64
        assert data["cameras"].shape == (3, 2, 3)
        assert data["camera_present"].dtype == np.bool_
        assert data["camera_present"].tolist() == [True, False, True]
        assert data["embeddings"].dtype == np.float32
        assert data["embeddings"].shape == (3, 4)
        assert data["gt_offsets"].tolist() == [0, 2, 2, 3]
        assert data["gt_ids"].dtype == np.int64
        assert data["gt_boxes"].dtype == np.float32
        assert data["gt_boxes"].shape == (3, 4)
        meta = json.loads(str(data["meta"].item()))
    assert meta["geometry"] == "axis_aligned"
    assert meta["fps"] is None
    assert meta["image_size"] == [1280.0, 720.0]
    assert meta["embedding_dim"] == 4
    assert meta["has_timestamps"] is True
    assert meta["has_cameras"] is True
    assert meta["has_embeddings"] is True
    assert meta["has_gt"] is True
    assert meta["num_frames"] == 3
    assert meta["metadata"] == {"video": "clip", "nested": {"ok": True}}


@pytest.mark.parametrize("compressed", [False, True], ids=["uncompressed", "compressed"])
def test_oriented_round_trip_with_oriented_gt(tmp_path: Path, compressed: bool) -> None:
    cache = oriented_writer().build()
    assert cache.geometry == "oriented"
    assert cache.embedding_dim == 3
    assert not cache.has_timestamps
    assert not cache.has_cameras
    assert cache.has_embeddings
    assert cache.has_gt
    frame = cache[0]
    assert frame.detections.shape == (2, 7)
    assert frame.gt_boxes is not None
    assert frame.gt_boxes.shape == (2, 5)

    path = tmp_path / f"oriented-{compressed}.npz"
    writer_result = oriented_writer().save(path, compressed=compressed)
    assert isinstance(writer_result, SequenceCache)
    loaded = SequenceCache.load(path)
    check_frames_bit_exact(cache, loaded)
    assert loaded.ground_truth()[0][1].shape == (2, 5)
    assert loaded.ground_truth()[1][0].shape == (0,)


def test_save_cache_and_load_cache_convenience(tmp_path: Path) -> None:
    cache = axis_writer().build()
    path = tmp_path / "convenience.npz"
    assert save_cache(cache, path, compressed=True) is None
    loaded = load_cache(path)
    check_frames_bit_exact(cache, loaded)


def test_writer_snapshots_reused_frame_arrays() -> None:
    writer = CacheWriter(fps=30)
    detections = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
    camera = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)
    embeddings = np.array([[1, 0]], dtype=np.float32)
    gt_ids = np.array([1], dtype=np.int64)
    gt_boxes = np.array([[0, 0, 10, 10]], dtype=np.float32)
    for x in (0, 100):
        detections[:, [0, 2]] = x, x + 10
        camera[0, 2] = x
        embeddings[0, 0] = x
        gt_ids[0] = x
        gt_boxes[:, [0, 2]] = x, x + 10
        writer.append(
            detections,
            camera=camera,
            embeddings=embeddings,
            gt_ids=gt_ids,
            gt_boxes=gt_boxes,
        )
    cache = writer.build()
    assert [frame.detections[0, 0].item() for frame in cache] == [0.0, 100.0]
    assert [frame.camera[0, 2].item() for frame in cache] == [0.0, 100.0]
    assert [frame.embeddings[0, 0].item() for frame in cache] == [0.0, 100.0]
    assert [frame.gt_ids[0].item() for frame in cache] == [0, 100]
    assert [frame.gt_boxes[0, 0].item() for frame in cache] == [0.0, 100.0]


def test_writer_snapshots_reused_longlong_ids() -> None:
    writer = CacheWriter(fps=30)
    ids = np.array([1], dtype=np.longlong)
    boxes = np.zeros((1, 4), dtype=np.float32)
    for value in (1, 2):
        ids[0] = value
        writer.append(np.zeros((1, 6), dtype=np.float32), gt_ids=ids, gt_boxes=boxes)
    cache = writer.build()
    assert [frame.gt_ids[0].item() for frame in cache] == [1, 2]


def test_replay_matches_direct_update_and_feeds_evaluate(tmp_path: Path) -> None:
    cache = axis_writer().build()
    path = tmp_path / "replay.npz"
    cache.save(path)
    loaded = load_cache(path)

    direct = Tracker("botsort", appearance=True, confirm_hits=1)
    replayed = Tracker("botsort", appearance=True, confirm_hits=1)
    direct_tracks = [
        direct.update(
            frame.detections,
            timestamp=frame.timestamp,
            camera=frame.camera,
            embeddings=frame.embeddings,
        )
        for frame in loaded
    ]
    tracks = loaded.replay(replayed)
    assert len(tracks) == len(direct_tracks) == len(loaded)
    for expected, actual in zip(direct_tracks, tracks, strict=True):
        for field in FRAME_FIELDS:
            assert np.array_equal(getattr(expected, field), getattr(actual, field)), field
            assert getattr(expected, field).tobytes() == getattr(actual, field).tobytes(), field

    gt = loaded.ground_truth()
    assert len(gt) == len(loaded)
    result = tracky.eval.evaluate(gt, tracks)
    expected_result = tracky.eval.evaluate(gt, direct_tracks)
    assert result == expected_result
    assert result.hota == pytest.approx(0.9332658319773094, abs=1e-12)
    assert result.mota == 1.0


def test_replay_without_optional_arrays_uses_fps(tmp_path: Path) -> None:
    writer = CacheWriter(fps=30)
    frames = [
        np.array([[10, 10, 30, 50, 0.9, 0]], dtype=np.float32),
        np.array([[12, 10, 32, 50, 0.9, 0]], dtype=np.float32),
        np.zeros((0, 6), dtype=np.float32),
    ]
    for frame in frames:
        writer.append(frame)
    cache = writer.build()
    assert not cache.has_timestamps
    assert not cache.has_cameras
    assert not cache.has_embeddings
    assert not cache.has_gt
    path = tmp_path / "plain.npz"
    cache.save(path)
    loaded = load_cache(path)
    assert loaded.fps == 30.0
    direct = Tracker("bytetrack", fps=30)
    replayed = Tracker("bytetrack", fps=30)
    expected = [direct.update(frame) for frame in frames]
    actual = loaded.replay(replayed)
    for left, right in zip(expected, actual, strict=True):
        for field in FRAME_FIELDS:
            assert np.array_equal(getattr(left, field), getattr(right, field)), field
    with pytest.raises(ValueError, match="no ground truth"):
        loaded.ground_truth()


def test_empty_writer_builds_an_empty_cache(tmp_path: Path) -> None:
    cache = CacheWriter().build()
    assert len(cache) == 0
    assert list(cache) == []
    assert cache.embedding_dim is None
    assert not cache.has_timestamps
    assert not cache.has_cameras
    assert not cache.has_embeddings
    assert not cache.has_gt
    path = tmp_path / "empty.npz"
    cache.save(path)
    loaded = load_cache(path)
    assert len(loaded) == 0
    assert loaded.geometry == "axis_aligned"


def test_empty_frame_may_omit_embeddings(tmp_path: Path) -> None:
    writer = CacheWriter()
    writer.append(
        np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32),
        embeddings=np.array([[1, 0, 0]], dtype=np.float32),
    )
    writer.append(np.zeros((0, 6), dtype=np.float32))
    cache = writer.build()
    assert cache.has_embeddings
    assert cache.embedding_dim == 3
    assert cache[1].embeddings is not None
    assert cache[1].embeddings.shape == (0, 3)
    path = tmp_path / "empty-embeddings.npz"
    cache.save(path)
    check_frames_bit_exact(cache, load_cache(path))


@pytest.mark.parametrize(
    ("geometry", "detections", "message"),
    [
        ("axis_aligned", np.zeros((1, 7), dtype=np.float32), "shape \\[N, 6\\]"),
        ("oriented", np.zeros((1, 6), dtype=np.float32), "shape \\[N, 7\\]"),
        ("axis_aligned", np.zeros((3,), dtype=np.float32), "shape \\[N, 6\\]"),
        ("axis_aligned", np.array([["a", 0, 0, 0, 0, 0]]), "must hold numbers"),
        (
            "axis_aligned",
            np.array([[0, 0, 10, 10, np.nan, 0]], dtype=np.float32),
            "detections must be finite",
        ),
    ],
)
def test_writer_rejects_bad_detections(
    geometry: str, detections: np.ndarray[Any, Any], message: str
) -> None:
    writer = CacheWriter(geometry=geometry)
    with pytest.raises(ValueError, match=message):
        writer.append(detections)


def test_writer_rejects_changed_embedding_width() -> None:
    writer = CacheWriter()
    writer.append(np.zeros((2, 6), dtype=np.float32), embeddings=np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="width changed from 4 to 3"):
        writer.append(
            np.zeros((1, 6), dtype=np.float32), embeddings=np.zeros((1, 3), dtype=np.float32)
        )


def test_writer_rejects_mismatched_embedding_rows() -> None:
    writer = CacheWriter()
    with pytest.raises(ValueError, match="one row per detection"):
        writer.append(
            np.zeros((2, 6), dtype=np.float32), embeddings=np.zeros((1, 4), dtype=np.float32)
        )


def test_writer_rejects_changed_embedding_presence() -> None:
    writer = CacheWriter()
    writer.append(np.zeros((1, 6), dtype=np.float32), embeddings=np.zeros((1, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="embeddings are missing"):
        writer.append(np.zeros((1, 6), dtype=np.float32))
    other = CacheWriter()
    other.append(np.zeros((1, 6), dtype=np.float32))
    with pytest.raises(ValueError, match="embeddings given after frames without embeddings"):
        other.append(
            np.zeros((1, 6), dtype=np.float32), embeddings=np.zeros((1, 4), dtype=np.float32)
        )


def test_writer_rejects_bad_camera() -> None:
    writer = CacheWriter()
    with pytest.raises(ValueError, match=r"camera must have shape \[2, 3\]"):
        writer.append(np.zeros((1, 6), dtype=np.float32), camera=[[1, 0, 0]])
    with pytest.raises(ValueError, match="camera must hold numbers"):
        writer.append(np.zeros((1, 6), dtype=np.float32), camera=[["a", 0, 0], [0, 1, 0]])
    with pytest.raises(ValueError, match="camera must be finite"):
        writer.append(
            np.zeros((1, 6), dtype=np.float32),
            camera=[[np.nan, 0, 0], [0, 1, 0]],
        )


def test_writer_rejects_bad_ground_truth() -> None:
    writer = CacheWriter()
    with pytest.raises(ValueError, match="given together"):
        writer.append(np.zeros((1, 6), dtype=np.float32), gt_ids=[1])
    with pytest.raises(ValueError, match="given together"):
        writer.append(
            np.zeros((1, 6), dtype=np.float32),
            gt_boxes=np.zeros((1, 4), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="gt_ids has 2 values and gt_boxes has 1 rows"):
        writer.append(
            np.zeros((1, 6), dtype=np.float32),
            gt_ids=[1, 2],
            gt_boxes=np.zeros((1, 4), dtype=np.float32),
        )
    with pytest.raises(ValueError, match=r"gt_boxes must have shape \[M, 4\]"):
        writer.append(
            np.zeros((1, 6), dtype=np.float32),
            gt_ids=[1],
            gt_boxes=np.zeros((1, 5), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="gt_ids must be whole numbers"):
        writer.append(
            np.zeros((1, 6), dtype=np.float32),
            gt_ids=np.array([1.5]),
            gt_boxes=np.zeros((1, 4), dtype=np.float32),
        )


def test_writer_rejects_changed_presence() -> None:
    writer = CacheWriter()
    writer.append(np.zeros((1, 6), dtype=np.float32), timestamp=0.0)
    with pytest.raises(ValueError, match="timestamp presence changed"):
        writer.append(np.zeros((1, 6), dtype=np.float32))
    other = CacheWriter()
    other.append(
        np.zeros((1, 6), dtype=np.float32),
        gt_ids=[1],
        gt_boxes=np.zeros((1, 4), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="ground truth presence changed"):
        other.append(np.zeros((1, 6), dtype=np.float32))


def test_rejected_append_leaves_writer_unchanged() -> None:
    detections = [[0, 0, 10, 10, 0.9, 0]]

    writer = CacheWriter(fps=30)
    with pytest.raises(ValueError, match="camera must have shape"):
        writer.append(detections, timestamp=0.0, camera=[[1, 0]])
    writer.append(detections)
    cache = writer.build()
    assert len(cache) == 1
    assert not cache.has_timestamps
    assert not cache.has_cameras

    writer = CacheWriter(fps=30)
    with pytest.raises(ValueError, match="given together"):
        writer.append(detections, embeddings=[[1, 0, 0]], gt_ids=[1])
    writer.append(detections)
    cache = writer.build()
    assert not cache.has_embeddings
    assert cache.embedding_dim is None

    writer = CacheWriter(fps=30)
    with pytest.raises(ValueError, match="given together"):
        writer.append(detections, embeddings=[[1, 0]], gt_ids=[1])
    writer.append(detections, embeddings=[[1, 0, 0]])
    cache = writer.build()
    assert cache.has_embeddings
    assert cache.embedding_dim == 3


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"geometry": "round"}, "geometry must be 'axis_aligned' or 'oriented'"),
        ({"fps": 0}, "fps must be a finite number above 0"),
        ({"fps": -1}, "fps must be a finite number above 0"),
        ({"image_size": (0, 10)}, "image_size must be above 0"),
        ({"image_size": (10,)}, "image_size must be \\(width, height\\)"),
        ({"metadata": {"bad": object()}}, "metadata must be JSON-serializable"),
        ({"metadata": [1, 2]}, "metadata must be a dict"),
    ],
)
def test_writer_rejects_bad_options(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CacheWriter(**options)


def test_loading_rejects_wrong_detection_width(tmp_path: Path) -> None:
    path = tmp_path / "bad-width.npz"
    axis_writer().save(path)
    rewrite_npz(path, {"detections": np.zeros((3, 7), dtype=np.float32)})
    with pytest.raises(ValueError, match=r"detections must have shape \[N, 6\]"):
        load_cache(path)


def test_loading_rejects_mismatched_embedding_rows(tmp_path: Path) -> None:
    path = tmp_path / "bad-embedding-rows.npz"
    axis_writer().save(path)
    rewrite_npz(path, {"embeddings": np.zeros((5, 4), dtype=np.float32)})
    with pytest.raises(ValueError, match="embeddings has 5 rows but detections has 3"):
        load_cache(path)


def test_loading_rejects_changed_embedding_width(tmp_path: Path) -> None:
    path = tmp_path / "bad-embedding-width.npz"
    axis_writer().save(path)
    rewrite_npz(path, {"embeddings": np.zeros((3, 3), dtype=np.float32)})
    with pytest.raises(ValueError, match=r"embeddings must have shape \[N, 4\]"):
        load_cache(path)


def test_loading_rejects_mismatched_gt_lengths(tmp_path: Path) -> None:
    path = tmp_path / "bad-gt.npz"
    axis_writer().save(path)
    rewrite_npz(path, {"gt_ids": np.zeros((4,), dtype=np.int64)})
    with pytest.raises(ValueError, match="gt_ids has 4 values but gt_boxes has 3 rows"):
        load_cache(path)


def test_loading_rejects_bad_camera_shape(tmp_path: Path) -> None:
    path = tmp_path / "bad-camera.npz"
    axis_writer().save(path)
    rewrite_npz(path, {"cameras": np.zeros((3, 3, 3), dtype=np.float64)})
    with pytest.raises(ValueError, match=r"cameras must have shape \[3, 2, 3\]"):
        load_cache(path)


def test_loading_rejects_bad_offsets(tmp_path: Path) -> None:
    path = tmp_path / "bad-offsets.npz"
    axis_writer().save(path)
    rewrite_npz(path, {"det_offsets": np.array([0, 3, 2, 3], dtype=np.int64)})
    with pytest.raises(ValueError, match="det_offsets must be nondecreasing"):
        load_cache(path)


def test_loading_rejects_wrong_version(tmp_path: Path) -> None:
    path = tmp_path / "newer.npz"
    axis_writer().save(path)
    rewrite_npz(path, {"format_version": np.array(2, dtype=np.int64)})
    with pytest.raises(ValueError, match="unsupported cache format version 2"):
        load_cache(path)


def test_loading_rejects_bad_version_dtype(tmp_path: Path) -> None:
    path = tmp_path / "version-dtype.npz"
    axis_writer().save(path)
    rewrite_npz(path, {"format_version": np.array(1, dtype=np.int32)})
    with pytest.raises(ValueError, match="format_version must be a scalar int64"):
        load_cache(path)


def test_loading_rejects_missing_metadata_field(tmp_path: Path) -> None:
    path = tmp_path / "missing-meta.npz"
    axis_writer().save(path)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"].item()))
    del meta["has_gt"]
    rewrite_npz(path, {"meta": np.array(json.dumps(meta))})
    with pytest.raises(ValueError, match="cache metadata is missing 'has_gt'"):
        load_cache(path)


@pytest.mark.parametrize(
    ("meta", "message"),
    [
        ("{bad", "cache metadata is not valid JSON"),
        ('{"geometry": NaN}', "not allowed in cache metadata JSON"),
        ("[]", "cache metadata must be a JSON object"),
    ],
)
def test_loading_rejects_bad_metadata_json(tmp_path: Path, meta: str, message: str) -> None:
    path = tmp_path / "bad-meta.npz"
    axis_writer().save(path)
    rewrite_npz(path, {"meta": np.array(meta)})
    with pytest.raises(ValueError, match=message):
        load_cache(path)


def test_loading_rejects_unknown_metadata_field(tmp_path: Path) -> None:
    path = tmp_path / "unknown-meta.npz"
    axis_writer().save(path)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"].item()))
    meta["future"] = 1
    rewrite_npz(path, {"meta": np.array(json.dumps(meta))})
    with pytest.raises(ValueError, match="cache metadata has unknown field 'future'"):
        load_cache(path)


def test_loading_rejects_missing_and_unexpected_arrays(tmp_path: Path) -> None:
    path = tmp_path / "missing-array.npz"
    axis_writer().save(path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    del arrays["timestamps"]
    with path.open("wb") as handle:
        np.savez(handle, **arrays)
    with pytest.raises(ValueError, match="cache is missing arrays: timestamps"):
        load_cache(path)

    unexpected = tmp_path / "unexpected-array.npz"
    axis_writer().save(unexpected)
    rewrite_npz(unexpected, {"extra": np.zeros(1, dtype=np.float32)})
    with pytest.raises(ValueError, match="cache has unexpected arrays: extra"):
        load_cache(unexpected)


def test_loading_rejects_corrupt_truncated_and_garbage_files(tmp_path: Path) -> None:
    good = tmp_path / "good.npz"
    axis_writer().save(good)
    raw = good.read_bytes()

    truncated = tmp_path / "truncated.npz"
    truncated.write_bytes(raw[: len(raw) // 2])
    with pytest.raises(ValueError, match="cannot read cache"):
        load_cache(truncated)

    garbage = tmp_path / "garbage.npz"
    garbage.write_text("this is not an npz file", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot read cache"):
        load_cache(garbage)

    empty = tmp_path / "empty.npz"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="cannot read cache"):
        load_cache(empty)


def test_loading_never_uses_pickle(tmp_path: Path) -> None:
    path = tmp_path / "pickled.npz"
    axis_writer().save(path)
    rewrite_npz(
        path,
        {
            "detections": np.array([{"not": "allowed"}], dtype=object),
        },
    )
    with pytest.raises(ValueError, match="cannot read cache"):
        load_cache(path)


def test_loading_a_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cache(tmp_path / "missing.npz")


def test_saved_cache_rejects_pickled_meta(tmp_path: Path) -> None:
    path = tmp_path / "object-meta.npz"
    axis_writer().save(path)
    rewrite_npz(path, {"meta": np.array([{"a": 1}], dtype=object)})
    with pytest.raises(ValueError, match="cannot read cache"):
        load_cache(path)


def test_loading_an_npy_file_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "array.npy"
    np.save(path, np.zeros(3))
    with pytest.raises(ValueError, match=r"cannot read cache .*not an \.npz archive"):
        load_cache(path)
