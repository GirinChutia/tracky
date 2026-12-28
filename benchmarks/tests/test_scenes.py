"""Tests for the synthetic scene generator."""

from dataclasses import replace

import numpy as np
import pytest

from benchmarks.scenes import HIDDEN_COVERAGE, PRESETS, Scene, SceneConfig, _World, generate

SMALL = SceneConfig(seed=11, n_objects=40, n_frames=60)


@pytest.fixture(scope="module", params=sorted(PRESETS))
def preset_scene(request: pytest.FixtureRequest) -> Scene:
    return generate(replace(PRESETS[request.param], n_frames=25))


def test_same_config_is_byte_identical() -> None:
    config = replace(PRESETS["crowded-200"], n_frames=20, camera_motion=True, drop_rate=0.2)
    a, b = generate(config), generate(config)
    assert a.digest() == b.digest()
    for x, y in zip(a.frames, b.frames, strict=True):
        assert x.dets.tobytes() == y.dets.tobytes()
        assert x.gt_ids.tobytes() == y.gt_ids.tobytes()
        assert x.timestamp == y.timestamp


def test_seed_changes_the_data() -> None:
    assert generate(SMALL).digest() != generate(replace(SMALL, seed=12)).digest()


def test_shapes_dtypes_and_valid_boxes(preset_scene: Scene) -> None:
    for frame in preset_scene.frames:
        assert frame.dets.dtype == np.float32
        assert frame.dets.shape[1:] == (6,)
        assert frame.gt_ids.dtype == np.int64
        assert frame.gt_ids.shape == (len(frame.dets),)
        assert frame.gt_boxes.dtype == np.float32
        assert frame.gt_boxes.shape == (len(frame.gt_box_ids), 4)
        for boxes in (frame.dets[:, :4], frame.gt_boxes):
            assert np.isfinite(boxes).all()
            assert (boxes[:, 2:] > boxes[:, :2]).all()
        assert ((frame.dets[:, 4] > 0) & (frame.dets[:, 4] <= 1)).all()
        assert (frame.camera is None) or frame.camera.shape == (2, 3)


def test_true_boxes_stay_in_view(preset_scene: Scene) -> None:
    config = preset_scene.config
    limit = np.array([config.image_width, config.image_height] * 2, dtype=np.float32)
    for frame in preset_scene.frames:
        assert (frame.gt_boxes >= -0.01).all()
        assert (frame.gt_boxes <= limit + 0.01).all()


def test_ids_are_consistent() -> None:
    scene = generate(replace(SMALL, n_classes=3, box_noise=0.01))
    classes: dict[int, float] = {}
    for frame in scene.frames:
        assert len(set(frame.gt_box_ids.tolist())) == len(frame.gt_box_ids)
        found = frame.gt_ids[frame.gt_ids >= 0]
        assert len(set(found.tolist())) == len(found)
        assert set(found.tolist()) <= set(frame.gt_box_ids.tolist()) <= set(range(40))
        truth = dict(zip(frame.gt_box_ids.tolist(), frame.gt_boxes, strict=True))
        for det, gt_id in zip(frame.dets, frame.gt_ids.tolist(), strict=True):
            if gt_id >= 0:
                assert classes.setdefault(gt_id, float(det[5])) == det[5]
                size = truth[gt_id][2:] - truth[gt_id][:2]
                assert (np.abs(det[:2] - truth[gt_id][:2]) < 0.2 * size).all()


def test_detection_order_is_shuffled() -> None:
    frame = generate(SMALL).frames[0]
    found = frame.gt_ids[frame.gt_ids >= 0]
    assert not (np.diff(found) > 0).all()


def test_frames_are_read_only() -> None:
    with pytest.raises(ValueError, match="read-only"):
        generate(SMALL).frames[0].dets[0, 0] = 1.0


def test_time_moves_forward_with_jitter() -> None:
    scene = generate(replace(SMALL, timestamp_jitter=0.49, n_frames=200))
    steps = np.diff([f.timestamp for f in scene.frames])
    assert (steps > 0).all()
    assert steps.std() > 0.005


def test_dropped_frames_leave_gaps() -> None:
    scene = generate(replace(SMALL, drop_rate=0.3, n_frames=200))
    steps = np.diff([f.timestamp for f in scene.frames]) * scene.config.fps
    assert len(scene.frames) == 200
    np.testing.assert_allclose(steps, np.round(steps), atol=1e-9)
    assert steps.min() >= 0.999
    assert steps.max() >= 2
    dropped = 1 - len(steps) / steps.sum()
    assert dropped == pytest.approx(0.3, abs=0.07)


def test_motion_scales_with_elapsed_time() -> None:
    config = replace(SMALL, drop_rate=0.4, accel_noise=0.0, speed=(20.0, 20.0))
    scene = generate(config)
    for old, new in zip(scene.frames, scene.frames[1:], strict=False):
        moved = np.abs(new.gt_boxes[:, :2] - old.gt_boxes[:, :2])
        travelled = np.median(np.hypot(moved[:, 0], moved[:, 1]))
        assert travelled == pytest.approx(20.0 * (new.timestamp - old.timestamp), rel=0.02)


def test_motion_follows_jittered_timestamps() -> None:
    speed = 100.0
    config = replace(
        SMALL, timestamp_jitter=0.4, accel_noise=0.0, box_noise=0.0, speed=(speed, speed)
    )
    scene = generate(config)
    limit = np.array([config.image_width, config.image_height])
    velocity = np.full((config.n_objects, 2), np.nan)
    checked = 0
    for old, new in zip(scene.frames, scene.frames[1:], strict=False):
        dt = new.timestamp - old.timestamp
        reach = speed * dt + 0.01
        free = (old.gt_boxes[:, :2] > reach).all(axis=1)
        free &= (old.gt_boxes[:, 2:] < limit - reach).all(axis=1)
        moved = (new.gt_boxes[:, :2] - old.gt_boxes[:, :2]).astype(np.float64)
        np.testing.assert_allclose(np.hypot(*moved[free].T), speed * dt, atol=0.01)
        # The same object keeps the same velocity until it bounces.
        known = free & ~np.isnan(velocity[:, 0])
        np.testing.assert_allclose(moved[known], velocity[known] * dt, atol=0.01)
        velocity[~free] = np.nan
        velocity[free] = moved[free] / dt
        checked += int(known.sum())
    assert checked > 1000


def test_bounce_reverses_velocity() -> None:
    config = replace(SMALL, n_objects=1, accel_noise=0.0)
    world = _World(config, np.random.default_rng(0))
    world.position = world.high - 1.0
    world.velocity = np.array([[100.0, 100.0]])
    world.step(0.1)
    np.testing.assert_allclose(world.velocity, [[-100.0, -100.0]])
    after_bounce = world.position.copy()
    world.step(0.1)
    np.testing.assert_allclose(world.position, after_bounce - 10.0)


def test_camera_affine_maps_static_background() -> None:
    config = replace(SMALL, camera_motion=True, speed=(0.0, 0.0), accel_noise=0.0, drop_rate=0.3)
    scene = generate(config)
    assert scene.frames[0].camera is None
    largest_move = 0.0
    for old, new in zip(scene.frames, scene.frames[1:], strict=False):
        assert new.camera is not None
        points = old.gt_boxes.reshape(-1, 2)
        mapped = points @ new.camera[:, :2].T + new.camera[:, 2]
        np.testing.assert_allclose(mapped, new.gt_boxes.reshape(-1, 2), atol=0.01)
        largest_move = max(largest_move, float(np.abs(mapped - points).max()))
    assert largest_move > 1.0


def test_static_camera_has_no_affine() -> None:
    assert all(f.camera is None for f in generate(SMALL).frames)


def _covered(boxes: np.ndarray, index: int) -> float:
    """Largest covered fraction of one box by a box with a lower bottom edge."""
    box = boxes[index]
    area = (box[2] - box[0]) * (box[3] - box[1])
    best = 0.0
    for other in boxes:
        if other[3] > box[3]:
            w = min(box[2], other[2]) - max(box[0], other[0])
            h = min(box[3], other[3]) - max(box[1], other[1])
            best = max(best, float(max(w, 0) * max(h, 0) / area))
    return best


def test_occlusion_lowers_scores_and_removes_detections() -> None:
    config = replace(PRESETS["crowded-200"], n_frames=15, miss_rate=0.0, false_positives=0.0)
    seen: list[tuple[float, float]] = []
    clear_total = clear_found = heavy_total = heavy_found = hidden = 0
    for frame in generate(config).frames:
        hidden += config.n_objects - len(frame.gt_box_ids)
        scores = dict(zip(frame.gt_ids.tolist(), frame.dets[:, 4].tolist(), strict=True))
        for row, gt_id in enumerate(frame.gt_box_ids.tolist()):
            covered = _covered(frame.gt_boxes, row)
            assert covered < HIDDEN_COVERAGE + 0.01
            if covered < 0.01:
                clear_total += 1
                clear_found += gt_id in scores
            elif covered > 0.5:
                heavy_total += 1
                heavy_found += gt_id in scores
            if gt_id in scores:
                seen.append((covered, scores[gt_id]))
    assert hidden > 0
    assert clear_found == clear_total
    assert heavy_found / heavy_total < 0.8
    clear = np.mean([s for c, s in seen if c < 0.01])
    heavy = np.mean([s for c, s in seen if c > 0.5])
    assert heavy < clear - 0.15


def test_miss_and_false_positive_rates() -> None:
    scene = generate(replace(SMALL, n_frames=300, miss_rate=0.15, false_positives=3.0))
    visible = sum(len(f.gt_box_ids) for f in scene.frames)
    found = sum(int((f.gt_ids >= 0).sum()) for f in scene.frames)
    false = sum(int((f.gt_ids < 0).sum()) for f in scene.frames)
    assert 1 - found / visible == pytest.approx(0.15, abs=0.01)
    assert false / len(scene.frames) == pytest.approx(3.0, abs=0.3)


def test_empty_preset_has_empty_and_full_frames() -> None:
    counts = [len(f.dets) for f in generate(PRESETS["empty"]).frames]
    assert 0.15 < np.mean([c == 0 for c in counts]) < 0.35
    assert max(counts) > 0


def test_no_objects_and_no_false_positives() -> None:
    scene = generate(replace(SMALL, n_objects=0, false_positives=0.0, occlusion=True, n_frames=3))
    assert all(f.dets.shape == (0, 6) and f.gt_boxes.shape == (0, 4) for f in scene.frames)


@pytest.mark.parametrize(
    "changes",
    [
        {"miss_rate": 1.5},
        {"drop_rate": 1.0},
        {"timestamp_jitter": 0.5},
        {"box_width": (0.0, 5.0)},
        {"box_height": (10.0, 5000.0)},
        {"speed": (5.0, 1.0)},
        {"fps": 0.0},
    ],
)
def test_bad_config_is_rejected(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="must"):
        replace(SMALL, **changes)  # type: ignore[arg-type]
