"""Deterministic synthetic scenes for benchmarking and testing 2D trackers.

Objects move with near-constant velocity in seconds. They bounce off the edges of
the area that the camera always sees, and keep their id. No object is ever
respawned, so ids are ``0 .. n_objects - 1`` for the whole scene.

The same config gives byte-identical output with the same NumPy version on the
same platform. ``Scene.digest()`` shows whether two scenes hold the same data.
"""

import hashlib
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

HIDDEN_COVERAGE = 0.9
"""An object covered at least this much by one front object is hidden."""

CAMERA_PAN = (0.08, 0.05)
"""Largest camera shift as a fraction of image width and height."""

CAMERA_ZOOM = 0.05
"""Largest relative zoom change."""


@dataclass(frozen=True)
class SceneConfig:
    """Settings for one scene. Sizes are in pixels and times in seconds."""

    seed: int = 0
    n_objects: int = 100
    n_frames: int = 300  # delivered frames; dropped frames are extra
    fps: float = 30.0
    image_width: int = 1920
    image_height: int = 1080
    box_width: tuple[float, float] = (20.0, 60.0)
    box_height: tuple[float, float] = (40.0, 120.0)
    speed: tuple[float, float] = (10.0, 150.0)  # pixels per second
    accel_noise: float = 20.0  # velocity random walk, pixels per second per sqrt(second)
    miss_rate: float = 0.05
    box_noise: float = 0.03  # standard deviation relative to box size
    false_positives: float = 2.0  # mean count per frame (Poisson)
    score_model: Literal["gaussian", "constant"] = "gaussian"
    score_mean: float = 0.8
    score_std: float = 0.1
    fp_score_mean: float = 0.35
    n_classes: int = 1
    occlusion: bool = False
    drop_rate: float = 0.0  # chance that a captured frame is not delivered
    blank_rate: float = 0.0  # chance that a delivered frame has no detections at all
    timestamp_jitter: float = 0.0  # fraction of the frame period, below 0.5
    camera_motion: bool = False

    def __post_init__(self) -> None:
        """Reject values that would give invalid scenes."""
        for name in ("miss_rate", "blank_rate"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not 0.0 <= self.drop_rate < 1.0:
            raise ValueError("drop_rate must be in [0, 1)")
        if not 0.0 <= self.timestamp_jitter < 0.5:
            raise ValueError("timestamp_jitter must be in [0, 0.5)")
        if self.n_objects < 0 or self.n_frames < 0 or self.n_classes < 1:
            raise ValueError("n_objects and n_frames must be >= 0, n_classes >= 1")
        if self.fps <= 0 or self.false_positives < 0 or self.box_noise < 0:
            raise ValueError("fps must be > 0; false_positives and box_noise >= 0")
        for name in ("box_width", "box_height"):
            low, high = getattr(self, name)
            if not 1.0 <= low <= high:
                raise ValueError(f"{name} must satisfy 1 <= min <= max")
        if not 0.0 <= self.speed[0] <= self.speed[1]:
            raise ValueError("speed must satisfy 0 <= min <= max")
        half_w, half_h = _safe_half_extent(self)
        if self.box_width[1] >= 2 * half_w or self.box_height[1] >= 2 * half_h:
            raise ValueError("boxes must fit inside the visible area")


@dataclass(frozen=True)
class Frame:
    """One delivered frame. All arrays are read-only."""

    dets: F32  # [N, 6]: x1, y1, x2, y2, score, class_id
    gt_ids: I64  # [N]: true object of each detection, -1 for a false positive
    gt_boxes: F32  # [G, 4]: true boxes of visible objects
    gt_box_ids: I64  # [G]
    timestamp: float
    camera: F32 | None  # [2, 3]: previous delivered frame to this one


@dataclass(frozen=True)
class Scene:
    """A config and the frames it produced."""

    config: SceneConfig
    frames: tuple[Frame, ...]

    def digest(self) -> str:
        """Return a SHA-256 hex digest of all frame data."""
        sha = hashlib.sha256()
        for frame in self.frames:
            arrays: list[NDArray[np.generic]] = [
                frame.dets,
                frame.gt_ids,
                frame.gt_boxes,
                frame.gt_box_ids,
            ]
            if frame.camera is not None:
                arrays.append(frame.camera)
            sha.update(np.float64(frame.timestamp).tobytes())
            sha.update(bytes([len(arrays)]))
            for array in arrays:
                sha.update(f"{array.dtype.str}{array.shape}".encode())
                sha.update(array.tobytes())
        return sha.hexdigest()


def _safe_half_extent(config: SceneConfig) -> tuple[float, float]:
    """Half size of the area, around the image center, that is visible in every frame."""
    half_w, half_h = config.image_width / 2, config.image_height / 2
    if not config.camera_motion:
        return half_w, half_h
    zoom = 1.0 + CAMERA_ZOOM
    return (
        half_w / zoom - CAMERA_PAN[0] * config.image_width,
        half_h / zoom - CAMERA_PAN[1] * config.image_height,
    )


def _coverage(boxes: F64) -> F64:
    """For boxes [K, 4], the largest fraction of each covered by one box in front [K].

    A box with a lower bottom edge is in front.
    """
    if len(boxes) == 0:
        return np.zeros(0)
    x1, y1, x2, y2 = boxes.T
    inter_w = np.clip(np.minimum(x2[:, None], x2) - np.maximum(x1[:, None], x1), 0, None)
    inter_h = np.clip(np.minimum(y2[:, None], y2) - np.maximum(y1[:, None], y1), 0, None)
    in_front = y2[None, :] > y2[:, None]
    fraction = inter_w * inter_h * in_front / ((x2 - x1) * (y2 - y1))[:, None]
    return np.asarray(np.clip(fraction.max(axis=1), 0.0, 1.0), dtype=np.float64)


def _corners(centers: F64, sizes: F64) -> F64:
    """Turn centers [K, 2] and sizes [K, 2] into corner boxes [K, 4]."""
    return np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1)


def _scores(
    config: SceneConfig, rng: np.random.Generator, mean: float, count: int
) -> NDArray[np.float64]:
    """Draw detection scores [count]."""
    if config.score_model == "constant":
        return np.full(count, mean)
    return rng.normal(mean, config.score_std, count)


def _read_only(array: F32) -> F32:
    array.flags.writeable = False
    return array


def _read_only_ids(array: I64) -> I64:
    array.flags.writeable = False
    return array


class _World:
    """Object motion in world coordinates, which equal image pixels for an unmoved camera."""

    def __init__(self, config: SceneConfig, rng: np.random.Generator) -> None:
        """Place the objects. Arrays have one row per object [K, ...]."""
        n = config.n_objects
        mid = np.array([config.image_width / 2, config.image_height / 2])
        half = np.array(_safe_half_extent(config))
        self.sizes = np.stack(
            [rng.uniform(*config.box_width, n), rng.uniform(*config.box_height, n)], axis=1
        )
        self.low, self.high = mid - half + self.sizes / 2, mid + half - self.sizes / 2
        self.position: F64 = rng.uniform(self.low, self.high)
        speed = rng.uniform(*config.speed, n)
        heading = rng.uniform(0, 2 * math.pi, n)
        self.velocity: F64 = np.stack([speed * np.cos(heading), speed * np.sin(heading)], axis=1)
        self.classes = rng.integers(0, config.n_classes, n)
        self.config = config
        self.rng = rng

    def step(self, dt: float) -> None:
        """Move everything forward by dt seconds, bouncing off the edges."""
        noise = self.rng.standard_normal(self.position.shape)
        limit = self.config.speed[1]
        velocity = np.clip(
            self.velocity + self.config.accel_noise * math.sqrt(dt) * noise, -limit, limit
        )
        position = self.position + velocity * dt
        below, above = position < self.low, position > self.high
        position = np.where(below, 2 * self.low - position, position)
        position = np.where(above, 2 * self.high - position, position)
        self.position = np.clip(position, self.low, self.high)
        self.velocity = np.where(below | above, -velocity, velocity)


class _Camera:
    """A panning and zooming camera whose pose depends only on time."""

    def __init__(self, config: SceneConfig, rng: np.random.Generator) -> None:
        """Choose the phases of the motion."""
        self.moving = config.camera_motion
        self.mid = np.array([config.image_width / 2, config.image_height / 2])
        self.pan = np.array(
            [CAMERA_PAN[0] * config.image_width, CAMERA_PAN[1] * config.image_height]
        )
        self.phases = rng.uniform(0, 2 * math.pi, 3)

    def pose(self, time: float) -> tuple[F64, float]:
        """World point at the image center [2], and zoom."""
        if not self.moving:
            return self.mid, 1.0
        wave = np.sin(2 * math.pi * time / np.array([7.0, 5.0, 11.0]) + self.phases)
        return self.mid + self.pan * wave[:2], float(1.0 + CAMERA_ZOOM * wave[2])

    def affine(self, old: tuple[F64, float], new: tuple[F64, float]) -> F32:
        """The [2, 3] matrix taking old image points of the background to new ones."""
        ratio = new[1] / old[1]
        shift = self.mid * (1 - ratio) + new[1] * (old[0] - new[0])
        return _read_only(np.array([[ratio, 0, shift[0]], [0, ratio, shift[1]]], dtype=np.float32))


def _observe(
    config: SceneConfig,
    world: _World,
    pose: tuple[F64, float],
    rng: np.random.Generator,
    *,
    timestamp: float,
    camera: F32 | None,
) -> Frame:
    """Turn the current world state into one frame with noisy detections."""
    center, zoom = pose
    mid = np.array([config.image_width / 2, config.image_height / 2])
    n = config.n_objects
    ids = np.arange(n, dtype=np.int64)

    true_sizes = world.sizes * zoom
    true_centers = zoom * (world.position - center) + mid
    truth = _corners(true_centers, true_sizes)
    covered = _coverage(truth) if config.occlusion else np.zeros(n)
    visible = covered < HIDDEN_COVERAGE

    miss_chance = config.miss_rate + (1 - config.miss_rate) * covered**2
    found = np.flatnonzero(visible & (rng.random(n) >= miss_chance))
    k = len(found)
    noisy_centers = true_centers[found] + (
        rng.standard_normal((k, 2)) * config.box_noise * true_sizes[found]
    )
    noisy_sizes = true_sizes[found] * np.exp(rng.standard_normal((k, 2)) * config.box_noise)
    scores = _scores(config, rng, config.score_mean, k) * (1 - 0.5 * covered[found])

    n_false = int(rng.poisson(config.false_positives))
    fp_sizes = zoom * np.stack(
        [rng.uniform(*config.box_width, n_false), rng.uniform(*config.box_height, n_false)],
        axis=1,
    )
    fp_centers = rng.uniform(0, 1, (n_false, 2)) * (2 * mid)
    fp_scores = _scores(config, rng, config.fp_score_mean, n_false)

    dets = np.empty((k + n_false, 6), dtype=np.float32)
    dets[:, :4] = np.concatenate(
        [_corners(noisy_centers, noisy_sizes), _corners(fp_centers, fp_sizes)]
    )
    dets[:, 4] = np.clip(np.concatenate([scores, fp_scores]), 0.01, 1.0)
    dets[:, 5] = np.concatenate([world.classes[found], rng.integers(0, config.n_classes, n_false)])
    det_ids = np.concatenate([ids[found], np.full(n_false, -1, dtype=np.int64)])
    order = rng.permutation(len(dets))
    if rng.random() < config.blank_rate:
        order = order[:0]

    return Frame(
        dets=_read_only(dets[order]),
        gt_ids=_read_only_ids(det_ids[order]),
        gt_boxes=_read_only(truth[visible].astype(np.float32)),
        gt_box_ids=_read_only_ids(ids[visible]),
        timestamp=timestamp,
        camera=camera,
    )


def generate(config: SceneConfig) -> Scene:
    """Build the scene for a config."""
    seeds = np.random.SeedSequence(config.seed).spawn(4)
    world_rng, det_rng, time_rng, camera_rng = (np.random.default_rng(s) for s in seeds)
    world = _World(config, world_rng)
    camera = _Camera(config, camera_rng)

    frames: list[Frame] = []
    previous: tuple[F64, float] | None = None
    time = 0.0
    capture = 0
    while len(frames) < config.n_frames:
        if capture > 0:
            jitter = float(time_rng.uniform(-1.0, 1.0)) * config.timestamp_jitter
            new_time = (capture + jitter) / config.fps
            world.step(new_time - time)
            time = new_time
        capture += 1
        if frames and time_rng.random() < config.drop_rate:
            continue
        pose = camera.pose(time)
        affine = None
        if config.camera_motion and previous is not None:
            affine = camera.affine(previous, pose)
        previous = pose
        frames.append(_observe(config, world, pose, det_rng, timestamp=time, camera=affine))
    return Scene(config, tuple(frames))


PRESETS: dict[str, SceneConfig] = {
    "steady-30": SceneConfig(seed=1, n_objects=30),
    "steady-100": SceneConfig(seed=2, n_objects=100),
    "steady-200": SceneConfig(seed=3, n_objects=200),
    "steady-500": SceneConfig(seed=4, n_objects=500),
    "crowded-200": SceneConfig(
        seed=5,
        n_objects=200,
        image_width=960,
        image_height=540,
        box_width=(30.0, 70.0),
        box_height=(70.0, 160.0),
        occlusion=True,
    ),
    "dropped-100": SceneConfig(seed=6, n_objects=100, drop_rate=0.3),
    "jitter-100": SceneConfig(seed=7, n_objects=100, timestamp_jitter=0.4),
    "camera-100": SceneConfig(seed=8, n_objects=100, camera_motion=True),
    "empty": SceneConfig(seed=9, n_objects=10, false_positives=0.2, blank_rate=0.25),
}
