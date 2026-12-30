"""Subprocess worker that runs competitor trackers in another Python environment.

The parent process (``benchmarks.compare``) writes one ``.npz`` input per sequence and
starts this script with the external interpreter, for example::

    /path/to/boxmot-venv/bin/python benchmarks/compare_worker.py probe boxmot
    /path/to/boxmot-venv/bin/python benchmarks/compare_worker.py run request.json

The worker only needs NumPy and the competitor package. It prints one JSON line for
``probe`` and writes an ``.npz`` of tracks and per-frame times for ``run``.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Make the repository root importable when this file is run directly by path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks import competitors


def _probe(package: str) -> int:
    """Print whether ``package`` is installed in this interpreter, as JSON."""
    try:
        result = competitors.probe(package)
    except Exception as error:
        result = {
            "package": package,
            "available": False,
            "version": None,
            "trackers": [],
            "camera_trackers": [],
            "error": str(error),
        }
    print(json.dumps(result))
    return 0


def _decode_image(path: str) -> NDArray[np.uint8]:
    """Read an image as BGR ``[height, width, 3]`` uint8, using OpenCV or Pillow."""
    try:
        import cv2  # type: ignore[import-not-found]  # noqa: PLC0415
    except ImportError:
        cv2 = None
    if cv2 is not None:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"could not read image {path!r}")
        return np.asarray(image, dtype=np.uint8)
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeError(
            "camera mode needs OpenCV or Pillow in the competitor environment "
            "(pip install opencv-python or pillow)"
        ) from error
    with Image.open(path) as picture:
        rgb = np.asarray(picture.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(rgb[..., ::-1])


def _run(request_path: Path) -> int:  # noqa: PLR0915
    """Run the trackers described by ``request_path`` and write the outputs."""
    request: dict[str, Any] = json.loads(request_path.read_text())
    package = str(request["package"])
    mode = str(request["mode"])
    tracker_names: list[str] = [str(name) for name in request["trackers"]]
    sequence_entries: list[dict[str, Any]] = list(request["sequences"])
    output_npz = Path(request["output_npz"])
    output_json = Path(request["output_json"])
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    version = competitors.package_version(package, import_fallback=True)
    errors: dict[str, str] = {}
    arrays: dict[str, NDArray[Any]] = {}
    versions: dict[str, str | None] = {}

    for entry in sequence_entries:
        seq_name = str(entry["name"])
        with np.load(Path(entry["input"]), allow_pickle=False) as data:
            frame_numbers = np.asarray(data["frame_numbers"], dtype=np.int64)
            detections = np.asarray(data["detections"], dtype=np.float32)
            det_offsets = np.asarray(data["det_offsets"], dtype=np.int64)
            image_size_array = np.asarray(data["image_size"], dtype=np.float64).reshape(-1)
            image_size = (
                (float(image_size_array[0]), float(image_size_array[1]))
                if image_size_array.size >= 2 and image_size_array[0] > 0
                else None
            )
            fps = float(np.asarray(data["fps"]).reshape(-1)[0])
            image_paths = (
                [str(path) for path in np.asarray(data["image_paths"]).tolist()]
                if "image_paths" in data
                else [""] * len(frame_numbers)
            )
        frame_count = len(frame_numbers)

        active: dict[str, Any] = {}
        for tracker in tracker_names:
            if tracker in errors:
                continue
            try:
                active[tracker] = competitors.create_tracker(
                    package,
                    tracker,
                    fps=fps,
                    image_size=image_size,
                    mode=mode,
                )
            except Exception as error:
                errors[tracker] = f"{type(error).__name__}: {error}"

        predictions: dict[str, list[tuple[NDArray[np.int64], NDArray[np.float32]]]] = {
            tracker: [] for tracker in active
        }
        times: dict[str, list[int]] = {tracker: [] for tracker in active}
        for index in range(frame_count):
            start_offset = int(det_offsets[index])
            stop_offset = int(det_offsets[index + 1])
            dets = np.ascontiguousarray(detections[start_offset:stop_offset])
            image: NDArray[np.uint8] | None = None
            if mode == "camera":
                path = image_paths[index] if index < len(image_paths) else ""
                if not path:
                    for tracker in list(active):
                        errors[tracker] = "camera mode needs image files; this source has none"
                        del active[tracker]
                    break
                image = _decode_image(path)
            for tracker, update in list(active.items()):
                dets_copy = dets.copy()
                try:
                    start = time.perf_counter_ns()
                    ids, boxes = update(dets_copy, image)
                    stop = time.perf_counter_ns()
                except Exception as error:
                    errors[tracker] = f"{type(error).__name__}: {error}"
                    del active[tracker]
                    continue
                predictions[tracker].append((ids, boxes))
                times[tracker].append(stop - start)

        for tracker in list(active):
            ids_list = [ids for ids, _ in predictions[tracker]]
            boxes_list = [boxes for _, boxes in predictions[tracker]]
            counts = np.asarray([len(ids) for ids in ids_list], dtype=np.int64)
            ids_flat = (
                np.concatenate(ids_list).astype(np.int64)
                if ids_list
                else np.empty(0, dtype=np.int64)
            )
            boxes_flat = (
                np.concatenate(boxes_list).astype(np.float32)
                if boxes_list
                else np.empty((0, 4), dtype=np.float32)
            )
            prefix = f"{tracker}::{seq_name}"
            arrays[f"{prefix}::counts"] = counts
            arrays[f"{prefix}::ids"] = ids_flat
            arrays[f"{prefix}::boxes"] = boxes_flat
            arrays[f"{prefix}::times_ns"] = np.asarray(times[tracker], dtype=np.int64)
            versions[tracker] = version

    saver: Callable[..., None] = np.savez
    saver(output_npz, **arrays)
    output_json.write_text(json.dumps({"versions": versions, "errors": errors}, indent=2) + "\n")
    return 0


def main(argv: list[str]) -> int:
    """Run the probe or run command."""
    if len(argv) == 3 and argv[1] == "probe":
        return _probe(argv[2])
    if len(argv) == 3 and argv[1] == "run":
        return _run(Path(argv[2]))
    print(
        "usage: compare_worker.py probe <package> | run <request.json>",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
