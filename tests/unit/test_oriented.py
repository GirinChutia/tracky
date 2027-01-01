"""Oriented boxes through the Python API, presets, engine and reference."""

# Test helpers deliberately accept untyped callback views.
# ruff: noqa: ANN401

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import tracky
from reference.geometry import normalize_angle as ref_normalize_angle
from reference.tracker import ReferenceEngine
from tracky import (
    Config,
    ConfigError,
    Custom,
    IoU,
    Match,
    ScoreLevels,
    StreamPool,
    Tracker,
    _core,
    _saving,
    _state,
    presets,
)

PRESETS = [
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
]


def oriented_frame(
    *,
    cx: float = 100.0,
    cy: float = 80.0,
    w: float = 40.0,
    h: float = 20.0,
    angle: float = 0.3,
    score: float = 0.95,
    class_id: float = 0.0,
) -> np.ndarray:
    """One oriented detection row as float32 [1, 7]."""
    return np.array([[cx, cy, w, h, angle, score, class_id]], dtype=np.float32)


def preset_kwargs(name: str) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"geometry": "oriented", "fps": 30}
    if name == "sfsort":
        kwargs["image_size"] = (640, 480)
    return kwargs


def needs_embeddings(name: str) -> bool:
    return name == "deepocsort"


def run_preset(name: str, style: str) -> None:
    tracker = Tracker(name, **preset_kwargs(name))
    embeddings = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    out = None
    for frame in range(6):
        rows = oriented_frame(
            cx=100.0 + 0.2 * frame,
            cy=80.0 + 0.1 * frame,
            angle=1.55 + 0.01 * frame,
        )
        if style == "rows":
            kwargs: dict[str, Any] = {"dets": rows}
        else:
            kwargs = {
                "boxes": rows[:, :5],
                "scores": rows[:, 5],
                "class_ids": rows[:, 6].astype(np.int32),
            }
        if needs_embeddings(name):
            kwargs["embeddings"] = embeddings
        out = tracker.update(**kwargs)
    assert out is not None
    assert out.boxes.dtype == np.float32
    assert out.boxes.shape == (1, 5), (name, style, out.boxes)
    assert out.ids.tolist() == [1]
    angles = out.boxes[:, 4]
    assert np.all((angles >= -math.pi / 2) & (angles < math.pi / 2))
    assert np.allclose(out.boxes[0, :2], [100.0 + 0.2 * 5, 80.0 + 0.1 * 5], atol=1.0)


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("style", ["rows", "separate"])
def test_every_preset_runs_on_oriented_input(name: str, style: str) -> None:
    run_preset(name, style)


def test_wrong_shapes_raise_clear_value_errors() -> None:
    oriented = Tracker("bytetrack", geometry="oriented", fps=30, confirm_hits=1)
    axis = Tracker("bytetrack", fps=30, confirm_hits=1)
    box = [100.0, 80.0, 40.0, 20.0, 0.3]
    det6 = np.array([[60.0, 70.0, 140.0, 90.0, 0.9, 0.0]], dtype=np.float32)
    det7 = np.array([[*box, 0.9, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match=r"shape \[N, 7\]"):
        oriented.update(det6)
    with pytest.raises(ValueError, match=r"shape \[N, 5\]"):
        oriented.update(boxes=np.array([box[:4]]), scores=[0.9])  # type: ignore[list-item]
    with pytest.raises(ValueError, match=r"shape \[N, 6\]"):
        axis.update(det7)
    with pytest.raises(ValueError, match=r"shape \[N, 4\]"):
        axis.update(boxes=np.array([box]), scores=[0.9])
    # The right shapes work for their own geometry.
    assert oriented.update(det7).boxes.shape == (1, 5)
    assert axis.update(det6).boxes.shape == (1, 4)


def test_smooth_rotation_across_wraparound_and_quarter_turn_flips() -> None:
    tracker = Tracker("bytetrack", geometry="oriented", fps=30, confirm_hits=1)
    angle = 1.35
    out = None
    for frame in range(90):
        angle += 0.04
        out = tracker.update(oriented_frame(angle=angle, cx=200.0, cy=150.0, w=40.0, h=20.0))
        assert out.ids.tolist() == [1], frame
        assert np.all((out.boxes[:, 4] >= -math.pi / 2) & (out.boxes[:, 4] < math.pi / 2))
    assert out is not None
    # Feed the same box turned by 90 degrees: w and h swap, angle shifts by pi/2.
    flipped = oriented_frame(
        angle=ref_normalize_angle(angle + math.pi / 2),
        cx=200.0,
        cy=150.0,
        w=20.0,
        h=40.0,
    )
    out = tracker.update(flipped)
    assert out.ids.tolist() == [1]
    assert abs(out.boxes[0, 2] - 40.0) < 2.0
    assert abs(out.boxes[0, 3] - 20.0) < 2.0
    assert -math.pi / 2 <= out.boxes[0, 4] < math.pi / 2


def test_camera_rotation_moves_oriented_boxes() -> None:
    tracker = Tracker("bytetrack", geometry="oriented", fps=30, include=("lost",), confirm_hits=1)
    first = tracker.update(oriented_frame(cx=100.0, cy=80.0, w=30.0, h=10.0, angle=0.3))
    before = first.boxes[0].copy()
    # A 90 degree rotation: x' = -y, y' = x. In this convention the visual rotation is -pi/2.
    out = tracker.update(
        np.zeros((0, 7), dtype=np.float32),
        camera=np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]),
    )
    after = out.boxes[0]
    assert abs(after[0] + 80.0) < 0.5
    assert abs(after[1] - 100.0) < 0.5
    expected = float(ref_normalize_angle(float(before[4]) - math.pi / 2))
    diff = (after[4] - expected + math.pi) % (2 * math.pi) - math.pi
    assert abs(diff) < 0.1


@pytest.mark.parametrize(
    "scenario",
    [
        "buffered",
        "bbsi",
        "height_overlap",
        "direction",
        "shape_mahalanobis",
        "tai",
        "last_seen",
    ],
)
def test_engine_matches_reference_on_random_oriented_scenes(  # noqa: PLR0912, PLR0915
    scenario: str,
) -> None:
    rng = np.random.default_rng(1234 + len(scenario))
    base: dict[str, Any] = {
        "strong": 0.5,
        "weak": 0.2,
        "new_track": 0.5,
        "strong_per_tenfold": 0.0,
        "new_track_per_tenfold": 0.0,
        "motion": (0, [0.35, 0.75, 0.05, 0.05, 1.0]),
        "replay_gaps": False,
        "confirm_hits": 1,
        "max_unseen_s": 1.0,
        "new_track_max_iou": 1.0,
        "max_tracks": 100,
        "same_class": True,
        "include": 5,
        "drop_invalid": False,
        "skip_bad_time": False,
        "edge_margin": 0.0,
        "edge_unseen_s": 1.0,
        "fade_s": 0.0,
        "fade_to": 0.5,
        "image_size": None,
        "appearance": None,
        "per_class": [],
        "class_groups": [],
    }
    if scenario == "buffered":
        base["stages"] = [(1, 7, [(0, 0.2)], 0.15, 0.0, [])]
    elif scenario == "bbsi":
        base["motion"] = (2, [])
        base["stages"] = [(1, 7, [(3, 0.0)], 1 / 3, 0.0, [])]
    elif scenario == "height_overlap":
        base["stages"] = [(1, 7, [(0, 0.0), (5, 0.0)], 0.1, 0.0, [])]
    elif scenario == "direction":
        base["replay_gaps"] = True
        base["stages"] = [
            (1, 7, [(0, 0.0)], 0.1, 0.0, [(0, 0.3, 3.0, 0.2)]),
            (1, 7, [(2, 0.0)], 0.1, 0.0, []),
        ]
    elif scenario == "shape_mahalanobis":
        base["stages"] = [
            (3, 7, [(0, 0.15)], 0.05, 0.0, [(4, 0.25, 0.0, 0.0), (5, 0.25, 0.0, 0.0)])
        ]
    elif scenario == "tai":
        base["motion"] = (2, [])
        base["new_track_max_iou"] = 0.5
        base["stages"] = [(1, 7, [(0, 0.0)], 0.6, 0.0, [])]
    else:
        base["stages"] = [
            (1, 7, [(0, 0.0)], 0.1, 0.0, []),
            (1, 7, [(2, 0.0)], 0.1, 0.0, []),
        ]
    if scenario == "last_seen":
        base["replay_gaps"] = False
    settings = dict(base)
    engine = _core._Engine(geometry=1, **settings)
    reference = ReferenceEngine(geometry="oriented", **settings)
    objects = [
        {
            "cx": 80.0 + 60.0 * k,
            "cy": 70.0 + 30.0 * (k % 2),
            "w": 26.0 + 4.0 * k,
            "h": 14.0 + 2.0 * k,
            "vx": 1.2 * (-1) ** k,
            "vy": 0.4 * (k % 3 - 1),
            "angle": -1.2 + 0.7 * k,
            "rate": 0.05 if scenario != "tai" else 0.0,
            "class_id": k % 2,
        }
        for k in range(4)
    ]
    for frame in range(24):
        rows = []
        for obj in objects:
            if rng.random() < 0.12:
                continue
            cx = obj["cx"] + obj["vx"] * frame
            cy = obj["cy"] + obj["vy"] * frame
            angle = obj["angle"] + obj["rate"] * frame
            w, h = obj["w"], obj["h"]
            if frame in (7, 17):
                # A 90-degree detector flip reports swapped width and height.
                w, h = h, w
                angle += math.pi / 2
            if frame % 5 == 0:
                angle += 2 * math.pi  # wraparound: the angle lies outside the canonical range
            score = float(rng.uniform(0.4, 1.0))
            rows.append([cx, cy, w, h, angle, score, float(obj["class_id"])])
        if scenario == "tai" and frame in (5, 13):
            # A detection rotated 90 degrees on top of object 0's box: low oriented IoU.
            obj = objects[0]
            cx = obj["cx"] + obj["vx"] * frame
            cy = obj["cy"] + obj["vy"] * frame
            rows.append([cx, cy, obj["h"], obj["w"], obj["angle"] + math.pi / 2, 0.95, 0.0])
        dets = np.array(rows, dtype=np.float32).reshape(-1, 7)
        time = frame / 30.0
        got = engine.update(dets, time)
        want = reference.update(dets, time)
        assert got[0].tolist() == want[0].tolist(), f"{scenario} frame {frame} ids"
        assert got[3].tolist() == want[3].tolist(), f"{scenario} frame {frame} classes"
        assert got[4].tolist() == want[4].tolist(), f"{scenario} frame {frame} det_index"
        assert got[5].tolist() == want[5].tolist(), f"{scenario} frame {frame} states"
        assert got[1].shape == want[1].shape
        if got[1].size:
            np.testing.assert_allclose(got[1][:, :4], want[1][:, :4], atol=0.8, rtol=1e-4)
            angle_diff = (got[1][:, 4] - want[1][:, 4] + math.pi / 2) % math.pi - math.pi / 2
            np.testing.assert_allclose(angle_diff, 0.0, atol=0.15)


def test_input_validation_drop_and_messages() -> None:
    tracker = Tracker("bytetrack", geometry="oriented", fps=30)
    cases = [
        (oriented_frame(w=0.0), "not a valid box"),
        (oriented_frame(h=-2.0), "not a valid box"),
        (oriented_frame(angle=float("nan")), "not a valid box"),
        (oriented_frame(cx=999_999.0, w=20.0), "not a valid box"),
        (oriented_frame(score=1.5), "invalid score"),
        (oriented_frame(class_id=1.5), "invalid class_id"),
    ]
    for row, message in cases:
        with pytest.raises(ValueError, match=message):
            tracker.update(row)
    assert tracker.stats.frames == 0

    dropping = Tracker("bytetrack", geometry="oriented", fps=30, invalid="drop", confirm_hits=1)
    rows = np.concatenate(
        [
            oriented_frame(cx=50.0, cy=50.0),
            oriented_frame(w=0.0),
            oriented_frame(angle=float("nan")),
            oriented_frame(cx=150.0, cy=50.0, angle=0.4, score=0.9),
        ],
        axis=0,
    )
    out = dropping.update(rows)
    assert out.ids.tolist() == [1, 2]
    assert dropping.stats.invalid_boxes == 2
    assert dropping.stats.frames == 1


def test_saving_schema_migrations_and_oriented_round_trip(tmp_path: Path) -> None:
    data = presets.bytetrack().to_dict()
    assert data["schema"] == 4
    assert data["geometry"] == "axis_aligned"
    # Schema 2: no geometry field, defaults to axis_aligned.
    two = dict(data)
    two["schema"] = 2
    del two["geometry"]
    assert Config.from_dict(two) == presets.bytetrack()
    # Schema 1: also lacks per_class and class_groups.
    one = dict(two)
    one["schema"] = 1
    del one["per_class"]
    del one["class_groups"]
    assert Config.from_dict(one) == presets.bytetrack()
    # Schema 3 oriented config saves and loads in both formats.
    config = presets.tracky(geometry="oriented", appearance=True)
    assert config.geometry == "oriented"
    assert Config.from_dict(config.to_dict()) == config
    for name in ("oriented.toml", "oriented.json"):
        path = tmp_path / name
        config.save(path)
        assert Config.load(path) == config


@pytest.mark.parametrize("schema", [1, 2])
def test_old_saved_state_metadata_loads_and_continues(schema: int) -> None:
    tracker = Tracker("bytetrack", fps=30, include=("lost",))
    for frame in range(8):
        axis_row = np.array([[100.0 + frame, 80.0, 140.0 + frame, 100.0, 0.9, 0.0]], np.float32)
        tracker.update(axis_row)
    data = tracker.to_state()
    meta, state_bytes = _state.decode(data)
    info = json.loads(meta)
    config = dict(info["config"])
    config["schema"] = schema
    del config["geometry"]
    if schema == 1:
        config.pop("per_class", None)
        config.pop("class_groups", None)
    info["config"] = config
    old_meta = json.dumps(info, allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    restored = Tracker.from_state(_state.encode(old_meta, state_bytes))
    assert restored.config == tracker.config
    assert restored.config.geometry == "axis_aligned"
    for frame in range(8, 12):
        dets = np.array([[100.0 + frame, 0.0, 140.0 + frame, 120.0, 0.9, 0.0]], np.float32)
        left = tracker.update(dets)
        right = restored.update(dets)
        assert left.ids.tolist() == right.ids.tolist()
        assert left.boxes.tobytes() == right.boxes.tobytes()


@pytest.mark.parametrize("name", ["bytetrack", "ocsort", "deepocsort"])
def test_oriented_state_round_trips_bit_identically(name: str) -> None:
    tracker = Tracker(name, geometry="oriented", fps=30, max_unseen_s=2.0)
    needs = needs_embeddings(name)
    for frame in range(20):
        rows = np.concatenate(
            [
                oriented_frame(cx=100.0 + 0.8 * frame, angle=1.4 + 0.02 * frame),
                oriented_frame(
                    cx=240.0 - 0.5 * frame,
                    cy=90.0,
                    w=24.0,
                    h=12.0,
                    angle=-1.3 + 0.01 * frame,
                    class_id=1.0,
                ),
            ],
            axis=0,
        )
        kwargs: dict[str, Any] = {"dets": rows}
        if needs:
            kwargs["embeddings"] = np.ones((2, 4), dtype=np.float32)
        if frame % 6 == 3:
            kwargs["camera"] = np.array([[1.02, 0.0, 0.2], [0.0, 0.99, -0.1]])
        tracker.update(**kwargs)
    data = tracker.to_state()
    restored = Tracker.from_state(data)
    assert restored.to_state() == data
    for frame in range(20, 30):
        rows = oriented_frame(cx=100.0 + 0.8 * frame, angle=1.4 + 0.02 * frame)
        kwargs = {"dets": rows}
        if needs:
            kwargs["embeddings"] = np.ones((1, 4), dtype=np.float32)
        left = tracker.update(**kwargs)
        right = restored.update(**kwargs)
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
            assert a.dtype == b.dtype, (name, field)
            assert a.tobytes() == b.tobytes(), (name, field, frame)
        assert restored.to_state() == tracker.to_state()


def test_reconfigure_rejects_geometry_change_atomically() -> None:
    tracker = Tracker("bytetrack", geometry="oriented", fps=30)
    frame = oriented_frame(angle=0.3)
    tracker.update(frame)
    before = tracker.to_state()
    with pytest.raises(ConfigError, match=r"Config\.geometry"):
        tracker.reconfigure("bytetrack", geometry="axis_aligned")
    assert tracker.to_state() == before
    assert tracker.config.geometry == "oriented"
    out = tracker.update(oriented_frame(angle=0.31))
    assert out.ids.tolist() == [1]
    assert out.boxes.shape == (1, 5)

    axis = Tracker("bytetrack", fps=30)
    axis.update(np.array([[100.0, 80.0, 140.0, 100.0, 0.9, 0.0]], np.float32))
    axis_before = axis.to_state()
    with pytest.raises(ConfigError, match=r"Config\.geometry"):
        axis.reconfigure("bytetrack", geometry="oriented")
    assert axis.to_state() == axis_before
    assert axis.config.geometry == "axis_aligned"


def test_custom_callback_receives_five_column_oriented_boxes() -> None:
    seen: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def callback(tracks: Any, dets: Any, pairs: Any) -> np.ndarray:
        seen.append(
            (
                tracks.boxes.copy(),
                dets.boxes.copy(),
                tracks.ids.copy(),
            )
        )
        assert tracks.boxes.dtype == np.float32
        assert dets.boxes.dtype == np.float32
        assert tracks.boxes.shape[1] == 5
        assert dets.boxes.shape[1] == 5
        return np.ones(len(pairs), dtype=np.float32)

    config = Config(
        stages=[Match(similarity=IoU() * Custom(callback), min_similarity=0.1)],
        scores=ScoreLevels(strong=0.5, weak=0.5, new_track=0.5),
        geometry="oriented",
    )
    tracker = Tracker(config, fps=30)
    tracker.update(oriented_frame(cx=100.0, angle=0.3))
    tracker.update(oriented_frame(cx=101.0, angle=0.32))
    assert len(seen) == 1
    track_boxes, det_boxes, ids = seen[0]
    assert ids.tolist() == [1]
    assert track_boxes[0, 0] == pytest.approx(100.0, abs=1.0)
    assert track_boxes[0, 2] == pytest.approx(40.0, abs=1.0)
    assert -math.pi / 2 <= track_boxes[0, 4] < math.pi / 2
    assert det_boxes.shape == (1, 5)
    assert det_boxes[0, 0] == pytest.approx(101.0)
    assert det_boxes[0, 4] == pytest.approx(0.32, abs=1e-5)


def test_stream_pool_with_oriented_trackers() -> None:
    with StreamPool("bytetrack", workers=2, geometry="oriented", confirm_hits=1) as pool:
        pool.add("cam")
        first = pool.submit("cam", oriented_frame(angle=0.2), timestamp=0.0).result()
        assert first.boxes.shape == (1, 5)
        assert -math.pi / 2 <= first.boxes[0, 4] < math.pi / 2
        second = pool.submit(
            "cam",
            boxes=oriented_frame(cx=101.0, angle=0.21)[:, :5],
            scores=[0.95],
            class_ids=[0],
            timestamp=0.1,
        ).result()
        assert second.ids.tolist() == [1]
        assert second.boxes.shape == (1, 5)
        with pytest.raises(ValueError, match=r"shape \[N, 7\]"):
            pool.submit(
                "cam",
                np.array([[100.0, 80.0, 140.0, 100.0, 0.9, 0.0]], np.float32),
                timestamp=0.2,
            ).result()


def test_small_boxes_at_large_coordinates_keep_tracking() -> None:
    rows = np.zeros((64, 7), dtype=np.float32)
    rows[:, 0] = 900_000 + np.arange(64) * 20
    rows[:, 1] = 100
    rows[:, 2:4] = 0.01
    rows[:, 5] = 0.9
    tracker = Tracker("sort", geometry="oriented", fps=30, confirm_hits=1)
    first = tracker.update(rows)
    assert first.ids.tolist() == list(range(1, 65))
    second = tracker.update(rows)
    assert second.ids.tolist() == first.ids.tolist()


def test_explain_shows_geometry() -> None:
    text = Tracker("bytetrack", geometry="oriented").explain()
    assert "geometry              oriented" in text


def test_all_presets_accept_geometry_and_config_validates_it() -> None:
    for name in PRESETS:
        config = tracky.presets.PRESETS[name](geometry="oriented")
        assert config.geometry == "oriented"
    with pytest.raises(ConfigError, match="geometry must be 'axis_aligned' or 'oriented'"):
        Config(
            stages=[Match()],
            scores=ScoreLevels(strong=0.5, weak=0.5),
            geometry="round",  # type: ignore[arg-type]
        )
    with pytest.raises(ConfigError, match="geometry must be 'axis_aligned' or 'oriented'"):
        presets.bytetrack(geometry="round")  # type: ignore[arg-type]
    assert _saving.to_dict(presets.sort(geometry="oriented"))["geometry"] == "oriented"
