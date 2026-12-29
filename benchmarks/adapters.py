"""Adapters that plug trackers into the benchmark runner.

To add a tracker, write a class that matches ``Adapter`` and call
``REGISTRY.register(MyAdapter(), requires=("my_package",))``. Import the package
inside ``create``, not at module level.
"""

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from benchmarks.scenes import SceneConfig

Update = Callable[[NDArray[np.float32], float, NDArray[np.float32] | None], object]
"""Takes detections [N, 6], a timestamp in seconds and a camera matrix.

The matrix is read-only [2, 3] and maps the previous frame to this one, or is None.
"""


class Adapter(Protocol):
    """What the runner needs from a tracker."""

    @property
    def name(self) -> str:
        """Unique name used on the command line."""
        ...

    @property
    def version(self) -> str:
        """Version stored with the results."""
        ...

    def create(self, scene_config: SceneConfig) -> Update:
        """Return the update function of a new tracker."""
        ...


@dataclass(frozen=True)
class _Entry:
    adapter: Adapter
    requires: tuple[str, ...]


class Registry:
    """Adapters by name, in the order they were added."""

    def __init__(self) -> None:
        """Start empty."""
        self._entries: dict[str, _Entry] = {}

    def register(self, adapter: Adapter, requires: tuple[str, ...] = ()) -> None:
        """Add an adapter. ``requires`` names the modules it imports."""
        if adapter.name in self._entries:
            raise ValueError(f"adapter {adapter.name!r} is already registered")
        self._entries[adapter.name] = _Entry(adapter, requires)

    def names(self) -> list[str]:
        """All registered names."""
        return list(self._entries)

    def get(self, name: str) -> Adapter:
        """Return one adapter."""
        return self._entries[name].adapter

    def unavailable_reason(self, name: str) -> str | None:
        """Return why an adapter cannot run, or None if it can."""
        missing = [m for m in self._entries[name].requires if not _has_module(m)]
        return f"missing module: {', '.join(missing)}" if missing else None


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class NoopAdapter:
    """Does nothing, so its time is the harness overhead."""

    name = "noop"
    version = "1"

    def create(self, scene_config: SceneConfig) -> Update:
        """Return the update function."""

        def update(
            dets: NDArray[np.float32], timestamp: float, camera: NDArray[np.float32] | None
        ) -> object:
            return None

        return update


class GreedyIouTracker:
    """EXAMPLE ONLY, not a competitor: greedy overlap matching with no motion model.

    It exists to give the rig real work to time.
    """

    def __init__(self, min_iou: float = 0.3, lost_after_s: float = 1.0) -> None:
        """Start with no tracks."""
        self.min_iou = min_iou
        self.lost_after_s = lost_after_s
        self._boxes = np.empty((0, 4), dtype=np.float32)
        self._classes = np.empty(0, dtype=np.float32)
        self._ids = np.empty(0, dtype=np.int64)
        self._seen = np.empty(0, dtype=np.float64)
        self._next_id = 0

    def update(
        self,
        dets: NDArray[np.float32],
        timestamp: float,
        camera: NDArray[np.float32] | None = None,
    ) -> NDArray[np.int64]:
        """Take detections [N, 6] and return one track id per detection [N].

        The camera matrix is ignored.
        """
        alive = timestamp - self._seen <= self.lost_after_s
        boxes, classes = self._boxes[alive], self._classes[alive]
        ids, seen = self._ids[alive], self._seen[alive]

        out = np.full(len(dets), -1, dtype=np.int64)
        overlap = _iou(boxes, dets[:, :4])
        overlap[classes[:, None] != dets[None, :, 5]] = 0.0
        rows, cols = np.nonzero(overlap >= self.min_iou)
        best_first = np.argsort(-overlap[rows, cols], kind="stable")
        used_tracks: set[int] = set()
        for row, col in zip(rows[best_first].tolist(), cols[best_first].tolist(), strict=True):
            if row in used_tracks or out[col] >= 0:
                continue
            used_tracks.add(row)
            out[col] = ids[row]
            boxes[row] = dets[col, :4]
            seen[row] = timestamp

        new = np.flatnonzero(out < 0)
        out[new] = np.arange(self._next_id, self._next_id + len(new))
        self._next_id += len(new)
        self._boxes = np.concatenate([boxes, dets[new, :4]])
        self._classes = np.concatenate([classes, dets[new, 5]])
        self._ids = np.concatenate([ids, out[new]])
        self._seen = np.concatenate([seen, np.full(len(new), timestamp)])
        return out


def _iou(a: NDArray[np.float32], b: NDArray[np.float32]) -> NDArray[np.float32]:
    """Overlap over union of corner boxes a [M, 4] and b [N, 4], as [M, N]."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    size = np.clip(bottom_right - top_left, 0, None)
    inter = size[..., 0] * size[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.asarray(inter / union, dtype=np.float32)


class GreedyIouAdapter:
    """Adapter for the example tracker."""

    name = "greedy-iou"
    version = "1"

    def create(self, scene_config: SceneConfig) -> Update:
        """Return the update function."""
        return GreedyIouTracker().update


class TrackyAdapter:
    """tracky with one of its presets at default settings, timed by timestamps.

    Only ``botsort`` takes the scene's camera matrix. The other presets ignore it.
    """

    def __init__(self, preset: str) -> None:
        """Take the preset's name, such as ``"bytetrack"``."""
        self.preset = preset
        self.name = f"tracky-{preset}"

    @property
    def version(self) -> str:
        """The installed tracky's version."""
        import tracky  # noqa: PLC0415 (only needed to run it)

        return tracky.__version__

    def create(self, scene_config: SceneConfig) -> Update:
        """Return the update function of a new tracker."""
        import tracky  # noqa: PLC0415

        size = (scene_config.image_width, scene_config.image_height)
        tracker = tracky.Tracker(self.preset, image_size=size)

        if self.preset == "botsort":

            def update_with_camera(
                dets: NDArray[np.float32], timestamp: float, camera: NDArray[np.float32] | None
            ) -> object:
                return tracker.update(dets, timestamp, camera=camera)

            return update_with_camera

        def update(
            dets: NDArray[np.float32], timestamp: float, camera: NDArray[np.float32] | None
        ) -> object:
            return tracker.update(dets, timestamp)

        return update


REGISTRY = Registry()
REGISTRY.register(NoopAdapter())
REGISTRY.register(GreedyIouAdapter())
for _preset in ("botsort", "bytetrack", "cbiou", "ocsort", "sfsort", "sort", "tracky"):
    REGISTRY.register(TrackyAdapter(_preset), requires=("tracky",))
