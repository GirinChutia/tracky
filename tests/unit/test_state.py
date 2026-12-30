"""Saving and loading live tracker state."""

# The tests pass deliberately wrong values to check errors.
# ruff: noqa: ANN401

import dataclasses
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import tracky
from tracky import ClassOverride, Config, ConfigError, Tracker, _state, presets
from tracky.config import uses_appearance

PRESET_CASES: list[tuple[str, dict[str, Any], Config | None]] = [
    ("sort", {}, None),
    ("bytetrack", {}, None),
    ("ocsort", {}, None),
    ("cbiou", {}, None),
    ("sfsort", {"image_size": (1280, 720)}, None),
    ("botsort", {}, None),
    ("deepocsort", {}, None),
    ("tracky", {}, None),
    ("hybridsort", {}, None),
    ("boosttrack", {}, None),
    ("tracktrack", {}, None),
    ("tracky", {"reid": True}, None),
    (
        "config",
        {},
        dataclasses.replace(
            presets.bytetrack(),
            per_class={0: ClassOverride(confirm_hits=2, max_unseen_s=2.0)},
            class_groups=[[0, 1]],
        ),
    ),
]


def frames(count: int = 60) -> list[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    objects = [
        (80.0, 90.0, 50.0, 120.0, 2.2, 0.6, 0),
        (300.0, 180.0, 60.0, 90.0, -1.5, 0.4, 1),
        (500.0, 300.0, 40.0, 70.0, 1.0, -0.8, 2),
    ]
    out: list[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = []
    for frame_index in range(count):
        rows: list[list[float]] = []
        vectors: list[np.ndarray[Any, Any]] = []
        for i, (x, y, w, h, vx, vy, class_id) in enumerate(objects):
            if (frame_index + i * 5) % 13 in (4, 5):
                continue
            px = x + vx * frame_index
            py = y + vy * frame_index
            score = 0.92 if (frame_index + i) % 5 else 0.18
            rows.append([px, py, px + w, py + h, score, class_id])
            vector = np.zeros(6, dtype=np.float32)
            vector[class_id] = 1.0
            vector[(class_id + 1) % 6] = 0.2 + 0.01 * ((frame_index + i) % 7)
            vector /= np.linalg.norm(vector)
            vectors.append(vector)
        if frame_index % 17 == 0:
            rows.append([700.0, 500.0, 730.0, 530.0, 0.8, float(frame_index % 2)])
            vector = np.array([0.1, 0.9, 0.2, 0.3, 0.1, 0.05], dtype=np.float32)
            vectors.append(vector / np.linalg.norm(vector))
        dets = np.array(rows, dtype=np.float32).reshape(-1, 6)
        embeddings = (
            np.array(vectors, dtype=np.float32).reshape(-1, 6)
            if vectors
            else np.zeros((0, 6), dtype=np.float32)
        )
        out.append((dets, embeddings))
    return out


def make_tracker(name: str, options: dict[str, Any], config: Config | None) -> Tracker:
    if config is not None:
        return Tracker(config, fps=30, **options)
    return Tracker(name, fps=30, **options)


def assert_same_tracks(left: Any, right: Any, message: str = "") -> None:
    for field in (
        "ids",
        "boxes",
        "scores",
        "class_ids",
        "det_index",
        "states",
        "age_s",
        "unseen_s",
    ):
        a = getattr(left, field)
        b = getattr(right, field)
        assert np.array_equal(a, b), f"{field} {message}"
        assert a.tobytes() == b.tobytes(), f"{field} bytes {message}"


@pytest.mark.parametrize(
    ("name", "options", "config"),
    PRESET_CASES,
    ids=[
        "sort",
        "bytetrack",
        "ocsort",
        "cbiou",
        "sfsort",
        "botsort",
        "deepocsort",
        "tracky",
        "hybridsort",
        "boosttrack",
        "tracktrack",
        "tracky-reid",
        "per-class-groups",
    ],
)
def test_round_trip_mid_stream_every_preset(
    name: str, options: dict[str, Any], config: Config | None
) -> None:
    tracker = make_tracker(name, options, config)
    needs_embeddings = uses_appearance(tracker.config)
    scene = frames()
    for frame in range(25):
        dets, embeddings = scene[frame]
        tracker.update(dets, embeddings=embeddings if needs_embeddings else None)
    data = tracker.to_state()
    restored = Tracker.from_state(data)
    assert restored.config == tracker.config
    assert restored.stats == tracker.stats
    assert restored.explain() == tracker.explain()
    assert restored._preset == tracker._preset
    assert restored._preset_options == tracker._preset_options
    assert restored.to_state() == data
    for frame in range(25, len(scene)):
        dets, embeddings = scene[frame]
        left = tracker.update(dets, embeddings=embeddings if needs_embeddings else None)
        right = restored.update(dets, embeddings=embeddings if needs_embeddings else None)
        assert_same_tracks(left, right, f"{name} frame {frame}")
        assert restored.stats == tracker.stats
    assert restored.to_state() == tracker.to_state()


def test_custom_config_keeps_custom_preset_metadata() -> None:
    subject = Tracker(
        Config(
            stages=[tracky.Match(min_similarity=0.4)],
            scores=tracky.ScoreLevels(strong=0.5, weak=0.5, new_track=0.5),
        ),
        fps=15,
    )
    subject.update(frames(1)[0][0])
    restored = Tracker.from_state(subject.to_state())
    assert restored._preset is None
    assert restored._preset_options is None
    assert restored.explain() == subject.explain()
    assert restored.config == subject.config


def test_file_round_trip(tmp_path: Path) -> None:
    tracker = Tracker("tracky", fps=30, include=("lost",))
    for dets, _ in frames(20):
        tracker.update(dets)
    path = tmp_path / "tracker.state"
    tracker.save_state(path)
    assert path.read_bytes() == tracker.to_state()
    loaded = Tracker.load_state(path)
    assert loaded.to_state() == tracker.to_state()
    assert loaded.explain() == tracker.explain()
    assert loaded.stats == tracker.stats
    assert loaded.config == tracker.config
    loaded_str = Tracker.load_state(str(path))
    assert loaded_str.to_state() == tracker.to_state()
    for dets, _ in frames(40)[20:]:
        left = tracker.update(dets)
        right = loaded.update(dets)
        assert_same_tracks(left, right)
    assert loaded.stats == tracker.stats


def test_from_state_accepts_bytearray_and_memoryview() -> None:
    tracker = Tracker("bytetrack", fps=30)
    tracker.update(frames(1)[0][0])
    data = tracker.to_state()
    from_bytearray = Tracker.from_state(bytearray(data))
    from_memoryview = Tracker.from_state(memoryview(data))
    assert from_bytearray.to_state() == data
    assert from_memoryview.to_state() == data


def test_skipped_bad_time_frames_with_camera() -> None:
    tracker = Tracker("botsort", on_bad_time="skip", include=("lost",))
    scene = frames(20)
    tracker.update(scene[0][0], timestamp=0.0)
    tracker.update(scene[1][0], timestamp=0.1, camera=[[1, 0, -12.5], [0, 1, 3.25]])
    for timestamp, camera in [
        (0.05, [[1, 0, -2.0], [0, 1, 1.0]]),
        (0.08, [[1.1, 0, -1.0], [0, 0.9, 0.5]]),
    ]:
        assert len(tracker.update(scene[0][0], timestamp=timestamp, camera=camera)) == 0
    assert tracker.stats.skipped_frames == 2
    restored = Tracker.from_state(tracker.to_state())
    assert restored.stats == tracker.stats
    for frame in range(2, 20):
        timestamp = 0.1 + frame * 0.05
        camera = [[1, 0, -0.5], [0, 1, 0.25]]
        left = tracker.update(scene[frame][0], timestamp=timestamp, camera=camera)
        right = restored.update(scene[frame][0], timestamp=timestamp, camera=camera)
        assert_same_tracks(left, right, f"frame {frame}")
        assert restored.stats == tracker.stats
    assert restored.to_state() == tracker.to_state()


def test_include_tentative_and_lost() -> None:
    tracker = Tracker("tracktrack", fps=10, include=("tentative", "lost"))
    row_a = np.array([[100, 100, 140, 180, 0.9, 0]], dtype=np.float32)
    row_b = np.array([[500, 100, 540, 180, 0.9, 0]], dtype=np.float32)
    tracker.update(row_a)
    tracker.update(row_a)
    tracks = tracker.update(row_b)
    assert set(tracks.states.tolist()) == {0, 2}
    restored = Tracker.from_state(tracker.to_state())
    assert restored.explain() == tracker.explain()
    for frame in range(12):
        dets = row_a if frame % 3 != 1 else np.vstack([row_a, row_b])
        if frame % 2:
            dets = row_b
        left = tracker.update(dets)
        right = restored.update(dets)
        assert_same_tracks(left, right, f"frame {frame}")
    assert restored.to_state() == tracker.to_state()


def test_after_reset() -> None:
    tracker = Tracker("ocsort", fps=10, include=("lost",))
    scene = frames(12)
    for dets, _ in scene[:6]:
        tracker.update(dets)
    tracker.reset()
    stats = tracker.stats
    restored = Tracker.from_state(tracker.to_state())
    assert restored.stats == stats
    assert restored.to_state() == tracker.to_state()
    for frame, (dets, _) in enumerate(scene[6:]):
        left = tracker.update(dets)
        right = restored.update(dets)
        assert_same_tracks(left, right, f"frame {frame}")
    assert restored.stats == tracker.stats
    assert restored.to_state() == tracker.to_state()
    # Ids continued after the reset and after the restore.
    assert restored.stats.tracks_started > 1
    restored_test = Tracker.from_state(tracker.to_state())
    out = restored_test.update(scene[0][0])
    assert out.ids.min() > 1


def _valid_parts(tracker: Tracker) -> tuple[bytes, bytes]:
    return _state.decode(tracker.to_state())


def test_bad_container_errors() -> None:
    tracker = Tracker("bytetrack", fps=30)
    tracker.update(frames(1)[0][0])
    data = tracker.to_state()
    with pytest.raises(ValueError, match="magic"):
        Tracker.from_state(b"BADMAGIC" + data[8:])
    newer = bytearray(data)
    newer[8:12] = struct.pack("<I", 3)
    with pytest.raises(ValueError, match=r"version 3"):
        Tracker.from_state(bytes(newer))
    with pytest.raises(ValueError, match="truncated"):
        Tracker.from_state(data[:-1])
    with pytest.raises(ValueError, match="truncated"):
        Tracker.from_state(data[:17])
    with pytest.raises(ValueError, match="truncated"):
        Tracker.from_state(b"")
    with pytest.raises(ValueError, match="trailing"):
        Tracker.from_state(data + b"\x00")
    corrupt_crc = bytearray(data)
    corrupt_crc[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC"):
        Tracker.from_state(bytes(corrupt_crc))


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_metadata_rejects_non_finite_json(token: str) -> None:
    tracker = Tracker("bytetrack", fps=30)
    tracker.update(frames(1)[0][0])
    meta, state = _valid_parts(tracker)
    text = meta.decode("utf-8")
    assert '"fps":30.0' in text
    bad_meta = text.replace('"fps":30.0', f'"fps":{token}').encode("utf-8")
    data = _state.encode(bad_meta, state)
    with pytest.raises(ValueError, match="metadata"):
        Tracker.from_state(data)


def test_metadata_rejects_duplicate_keys_and_bad_json() -> None:
    tracker = Tracker("bytetrack", fps=30)
    tracker.update(frames(1)[0][0])
    meta, state = _valid_parts(tracker)
    text = meta.decode("utf-8")
    duplicate = text[:-1] + ',"preset":null}'
    with pytest.raises(ConfigError, match="duplicate key"):
        Tracker.from_state(_state.encode(duplicate.encode("utf-8"), state))
    with pytest.raises(ValueError, match="metadata"):
        Tracker.from_state(_state.encode(b"{not json", state))


def test_metadata_is_strict() -> None:
    tracker = Tracker("bytetrack", fps=30)
    tracker.update(frames(1)[0][0])
    meta, state = _valid_parts(tracker)
    base = json.loads(meta)

    def encoded(value: object) -> bytes:
        return _state.encode(json.dumps(value, allow_nan=False).encode("utf-8"), state)

    missing = dict(base)
    del missing["preset"]
    with pytest.raises(ConfigError, match="preset is missing"):
        Tracker.from_state(encoded(missing))
    extra = {**base, "extra": None}
    with pytest.raises(ConfigError, match="extra"):
        Tracker.from_state(encoded(extra))
    bad_options = dict(base)
    bad_options["options"] = {**base["options"], "invalid": "ignore"}
    with pytest.raises(ConfigError, match="invalid must be"):
        Tracker.from_state(encoded(bad_options))
    bad_include = dict(base)
    bad_include["options"] = {**base["options"], "include": ["confirmed"]}
    with pytest.raises(ConfigError, match="include must hold only"):
        Tracker.from_state(encoded(bad_include))
    bad_preset = {**base, "preset": "unknown"}
    with pytest.raises(ConfigError, match="unknown preset"):
        Tracker.from_state(encoded(bad_preset))
    bad_preset_options = {**base, "preset_options": {"unknown": 1}}
    with pytest.raises(ConfigError, match="unknown option"):
        Tracker.from_state(encoded(bad_preset_options))
    null_preset_options = {**base, "preset_options": None}
    with pytest.raises(ConfigError, match="preset_options must be"):
        Tracker.from_state(encoded(null_preset_options))
    bad_config = dict(base)
    bad_config["config"] = {**base["config"], "schema": 99}
    with pytest.raises(ConfigError, match="schema 99 is newer"):
        Tracker.from_state(encoded(bad_config))


def test_bad_state_bytes() -> None:
    tracker = Tracker("bytetrack", fps=30)
    tracker.update(frames(1)[0][0])
    meta, state = _valid_parts(tracker)
    for bad in [b"", b"not a state", state[:-1], state + b"\x00"]:
        with pytest.raises(ValueError, match="invalid state"):
            Tracker.from_state(_state.encode(meta, bad))
    nan_time = bytearray(state)
    assert nan_time[0] == 1
    nan_time[1:9] = struct.pack("<d", math.nan)
    with pytest.raises(ValueError, match="finite"):
        Tracker.from_state(_state.encode(meta, bytes(nan_time)))
    truncated_count = state[: len(state) - 20]
    with pytest.raises(ValueError, match="invalid state"):
        Tracker.from_state(_state.encode(meta, truncated_count))
