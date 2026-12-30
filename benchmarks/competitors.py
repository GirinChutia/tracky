"""Black-box adapters for competing tracking packages.

Only each package's documented public Python API is used, and only inside this module.
Imports are lazy so the benchmark runs when none of these packages is installed.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Update = Callable[
    [NDArray[np.float32], NDArray[np.uint8] | None],
    tuple[NDArray[np.int64], NDArray[np.float32]],
]


@dataclass(frozen=True)
class Package:
    """One competitor package and the trackers it exposes to the benchmark."""

    name: str
    module: str
    distribution: str
    trackers: tuple[str, ...]
    camera_trackers: tuple[str, ...]


PACKAGES: dict[str, Package] = {
    "boxmot": Package(
        name="boxmot",
        module="boxmot",
        distribution="boxmot",
        trackers=(
            "bytetrack",
            "ocsort",
            "botsort",
            "sfsort",
            "hybridsort",
            "deepocsort",
            "boosttrack",
            "occluboost",
        ),
        camera_trackers=(
            "bytetrack",
            "ocsort",
            "botsort",
            "hybridsort",
            "deepocsort",
            "boosttrack",
            "occluboost",
        ),
    ),
    "trackers": Package(
        name="trackers",
        module="trackers",
        distribution="trackers",
        trackers=("sort", "bytetrack", "ocsort", "botsort", "cbiou"),
        camera_trackers=("botsort", "ocsort"),
    ),
    "supervision": Package(
        name="supervision",
        module="supervision",
        distribution="supervision",
        trackers=("bytetrack",),
        camera_trackers=(),
    ),
    "norfair": Package(
        name="norfair",
        module="norfair",
        distribution="norfair",
        trackers=("iou",),
        camera_trackers=(),
    ),
    "similari": Package(
        name="similari",
        module="similari",
        distribution="similari-trackers-rs",
        trackers=("sort",),
        camera_trackers=(),
    ),
}
"""Known competitor packages, in presentation order."""

PACKAGE_NAMES: tuple[str, ...] = tuple(PACKAGES)


def tracker_name(package: str, tracker: str) -> str:
    """The CLI name of one competitor tracker, such as ``boxmot-botsort``."""
    return f"{package}-{tracker}"


def available_in_current(package: str) -> bool:
    """Whether ``package`` can be imported by this Python interpreter."""
    info = PACKAGES[package]
    try:
        return importlib.util.find_spec(info.module) is not None
    except (ImportError, ValueError):
        return False


def package_version(package: str, *, import_fallback: bool = False) -> str | None:
    """The installed version of ``package``, or None if it cannot be found."""
    info = PACKAGES[package]
    try:
        return importlib.metadata.version(info.distribution)
    except importlib.metadata.PackageNotFoundError:
        if not import_fallback:
            return None
        try:
            module = importlib.import_module(info.module)
        except Exception:
            return None
        value = getattr(module, "__version__", None)
        return str(value) if value is not None else None


def probe(package: str) -> dict[str, Any]:
    """Describe whether ``package`` is installed here, without running a tracker."""
    if package not in PACKAGES:
        raise ValueError(f"unknown competitor package {package!r}")
    info = PACKAGES[package]
    available = available_in_current(package)
    return {
        "package": package,
        "available": available,
        "version": package_version(package, import_fallback=available),
        "trackers": list(info.trackers),
        "camera_trackers": list(info.camera_trackers),
    }


def trackers_for_mode(package: str, mode: str) -> tuple[str, ...]:
    """The trackers of ``package`` that the benchmark can run in ``mode``."""
    info = PACKAGES[package]
    if mode == "boxes":
        return info.trackers
    if mode == "camera":
        return info.camera_trackers
    return ()


def create_tracker(
    package: str,
    tracker: str,
    *,
    fps: float,
    image_size: tuple[float, float] | None,
    mode: str,
) -> Update:
    """Create one competitor tracker through its public API.

    Returns ``update(dets, image) -> (ids, boxes)``. ``image`` is a uint8
    ``[height, width, 3]`` BGR frame, as OpenCV gives it, and is only used in
    camera mode. The returned boxes are ``[N, 4]`` x1, y1, x2, y2.
    """
    if package not in PACKAGES:
        raise ValueError(f"unknown competitor package {package!r}")
    if mode not in ("boxes", "camera"):
        raise ValueError(f"{package} has no {mode} adapter in this benchmark")
    if tracker not in trackers_for_mode(package, mode):
        raise ValueError(f"{package} tracker {tracker!r} does not support mode {mode!r}")
    if package == "boxmot":
        return _boxmot(tracker, image_size=image_size, mode=mode)
    if package == "trackers":
        return _roboflow_trackers(tracker, fps=fps, mode=mode)
    if package == "supervision":
        return _supervision(tracker, fps=fps)
    if package == "norfair":
        return _norfair(tracker)
    if package == "similari":
        return _similari(tracker)
    raise ValueError(f"unknown competitor package {package!r}")


def _normalise_ids_boxes(
    ids: NDArray[np.int64], boxes: NDArray[np.float32]
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """Force a tracker's output into the benchmark's array types, keeping ids >= 0."""
    ids_array = np.asarray(ids, dtype=np.int64).reshape(-1)
    boxes_array = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    keep = ids_array >= 0
    if not bool(keep.all()):
        return np.ascontiguousarray(ids_array[keep]), np.ascontiguousarray(boxes_array[keep])
    return ids_array, boxes_array


def _boxmot(tracker: str, *, image_size: tuple[float, float] | None, mode: str) -> Update:
    """Adapter for boxmot's public tracker classes."""
    boxmot = importlib.import_module("boxmot")
    camera = mode == "camera"
    width, height = (int(image_size[0]), int(image_size[1])) if image_size else (1920, 1080)
    if tracker == "bytetrack":
        if camera:
            instance: Any = boxmot.ByteTrack(boxmot.ByteTrackConfig(use_cmc=True))
        else:
            instance = boxmot.ByteTrack()
    elif tracker == "ocsort":
        instance = boxmot.OcSort(boxmot.OcSortConfig(use_cmc=True)) if camera else boxmot.OcSort()
    elif tracker == "botsort":
        instance = boxmot.BotSort(boxmot.BotSortConfig(use_embeddings=False, use_cmc=camera))
    elif tracker == "sfsort":
        instance = boxmot.SFSORT(boxmot.SFSORTConfig(frame_width=width, frame_height=height))
    elif tracker == "hybridsort":
        instance = boxmot.HybridSort(boxmot.HybridSortConfig(use_embeddings=False, use_cmc=camera))
    elif tracker == "deepocsort":
        instance = boxmot.DeepOcSort(boxmot.DeepOcSortConfig(use_embeddings=False, use_cmc=camera))
    elif tracker == "boosttrack":
        instance = boxmot.BoostTrack(boxmot.BoostTrackConfig(use_embeddings=False, use_cmc=camera))
    elif tracker == "occluboost":
        instance = boxmot.OccluBoost(boxmot.OccluBoostConfig(use_embeddings=False, use_cmc=camera))
    else:
        raise ValueError(f"unknown boxmot tracker {tracker!r}")

    def update(
        dets: NDArray[np.float32], image: NDArray[np.uint8] | None
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        dets = np.ascontiguousarray(dets, dtype=np.float32)
        if camera:
            if image is None:
                raise ValueError("boxmot camera mode needs a decoded frame")
            rows = np.asarray(instance.update(dets, frame=image))
        else:
            rows = np.asarray(instance.update(dets))
        if rows.size == 0:
            return np.empty(0, dtype=np.int64), np.empty((0, 4), dtype=np.float32)
        return _normalise_ids_boxes(rows[:, 4].astype(np.int64), rows[:, :4].astype(np.float32))

    return update


def _roboflow_trackers(tracker: str, *, fps: float, mode: str) -> Update:
    """Adapter for the Roboflow ``trackers`` package."""
    roboflow = importlib.import_module("trackers")
    supervision = importlib.import_module("supervision")
    classes: dict[str, Any] = {
        "sort": roboflow.SORTTracker,
        "bytetrack": roboflow.ByteTrackTracker,
        "ocsort": roboflow.OCSORTTracker,
        "botsort": roboflow.BoTSORTTracker,
        "cbiou": roboflow.CBIoUTracker,
    }
    camera = mode == "camera"
    if camera:
        instance: Any = classes[tracker](frame_rate=float(fps), enable_cmc=True)
    elif tracker == "botsort":
        instance = classes[tracker](frame_rate=float(fps), enable_cmc=False)
    else:
        instance = classes[tracker](frame_rate=float(fps))

    def update(
        dets: NDArray[np.float32], image: NDArray[np.uint8] | None
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        dets = np.ascontiguousarray(dets, dtype=np.float32)
        detections = supervision.Detections(
            xyxy=dets[:, :4],
            confidence=dets[:, 4],
            class_id=dets[:, 5].astype(np.int64),
        )
        if camera:
            if image is None:
                raise ValueError("trackers camera mode needs a decoded frame")
            output = instance.update(detections, frame=image)
        else:
            output = instance.update(detections)
        if output.tracker_id is None or len(output) == 0:
            return np.empty(0, dtype=np.int64), np.empty((0, 4), dtype=np.float32)
        return _normalise_ids_boxes(
            output.tracker_id.astype(np.int64), output.xyxy.astype(np.float32)
        )

    return update


def _supervision(tracker: str, *, fps: float) -> Update:
    """Adapter for supervision's ByteTrack."""
    if tracker != "bytetrack":
        raise ValueError(f"unknown supervision tracker {tracker!r}")
    warnings.filterwarnings("ignore", category=FutureWarning, module=r"supervision(\..*)?")
    supervision = importlib.import_module("supervision")
    instance: Any = supervision.ByteTrack(frame_rate=float(fps))

    def update(
        dets: NDArray[np.float32], image: NDArray[np.uint8] | None
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        del image
        dets = np.ascontiguousarray(dets, dtype=np.float32)
        detections = supervision.Detections(
            xyxy=dets[:, :4],
            confidence=dets[:, 4],
            class_id=dets[:, 5].astype(np.int64),
        )
        output = instance.update_with_detections(detections)
        if output.tracker_id is None or len(output) == 0:
            return np.empty(0, dtype=np.int64), np.empty((0, 4), dtype=np.float32)
        return _normalise_ids_boxes(
            output.tracker_id.astype(np.int64), output.xyxy.astype(np.float32)
        )

    return update


def _norfair(tracker: str) -> Update:
    """Adapter for norfair's IoU tracker."""
    if tracker != "iou":
        raise ValueError(f"unknown norfair tracker {tracker!r}")
    norfair = importlib.import_module("norfair")
    instance: Any = norfair.Tracker(distance_function="iou", distance_threshold=0.7)

    def update(
        dets: NDArray[np.float32], image: NDArray[np.uint8] | None
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        del image
        dets = np.ascontiguousarray(dets, dtype=np.float32)
        points = dets[:, :4].astype(np.float64).reshape(-1, 2, 2)
        scores = dets[:, 4].astype(np.float64)
        detections = [
            norfair.Detection(points=points[i], scores=np.array([scores[i], scores[i]]))
            for i in range(len(dets))
        ]
        objects = instance.update(detections=detections)
        current = {id(detection) for detection in detections}
        ids: list[int] = []
        boxes: list[NDArray[np.float32]] = []
        for obj in objects:
            if obj.id is None or obj.last_detection is None:
                continue
            if id(obj.last_detection) not in current:
                continue
            ids.append(int(obj.id))
            boxes.append(np.asarray(obj.estimate, dtype=np.float32).reshape(-1)[:4])
        if not ids:
            return np.empty(0, dtype=np.int64), np.empty((0, 4), dtype=np.float32)
        return _normalise_ids_boxes(
            np.asarray(ids, dtype=np.int64), np.stack(boxes).astype(np.float32)
        )

    return update


def _similari(tracker: str) -> Update:
    """Adapter for similari-trackers-rs's SORT."""
    if tracker != "sort":
        raise ValueError(f"unknown similari tracker {tracker!r}")
    similari = importlib.import_module("similari")
    instance: Any = similari.Sort()
    make_box = similari.BoundingBox.new_with_confidence

    def update(
        dets: NDArray[np.float32], image: NDArray[np.uint8] | None
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        del image
        dets = np.ascontiguousarray(dets, dtype=np.float32)
        boxes_in = [
            (
                make_box(
                    float(row[0]),
                    float(row[1]),
                    float(row[2] - row[0]),
                    float(row[3] - row[1]),
                    float(row[4]),
                ).as_xyaah(),
                None,
            )
            for row in dets[:, :5].tolist()
        ]
        tracks = instance.predict(boxes_in)
        if not tracks:
            return np.empty(0, dtype=np.int64), np.empty((0, 4), dtype=np.float32)
        ids = np.fromiter((int(track.id) for track in tracks), dtype=np.int64, count=len(tracks))
        boxes = np.empty((len(tracks), 4), dtype=np.float32)
        for index, track in enumerate(tracks):
            left_top_width_height = track.predicted_bbox.as_ltwh()
            boxes[index] = (
                left_top_width_height.left,
                left_top_width_height.top,
                left_top_width_height.left + left_top_width_height.width,
                left_top_width_height.top + left_top_width_height.height,
            )
        return _normalise_ids_boxes(ids, boxes)

    return update
