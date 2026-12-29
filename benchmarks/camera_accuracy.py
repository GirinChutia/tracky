"""Accuracy with the camera motion of every frame: ``python -m benchmarks.camera_accuracy``.

    python -m benchmarks.camera_accuracy IMAGES DATASET RESULTS --detector SDP

IMAGES holds the sequences with their frames, as MOT17 has them: ``MOT17-02-SDP/img1``.
DATASET holds the labels in MOTChallenge format, as ``benchmarks.accuracy`` reads them.
The frames are the same for every detector, so the ``-SDP`` image folder of each
sequence is read for all of them. Pillow reads the images. It is not a dependency of
tracky, and it is imported only here.

Each sequence is tracked at the default settings of ``botsort``, ``bytetrack`` and
``ocsort``, and with ``CameraMotion()`` on every frame, given the boxes of all of its
detections. The results go to ``RESULTS/TRACKER/SEQUENCE.txt`` for the trackers
``botsort`` and one ``PRESET+camera`` for each tracker below. Score them with
``python -m benchmarks.accuracy score DATASET RESULTS --detector SDP --tracker botsort+camera``.
"""

import argparse
import configparser
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from benchmarks.threads import force_single_thread

# Set before NumPy loads, so that its libraries also use one thread.
force_single_thread()

import tracky  # noqa: E402

ImageReader = Callable[[Path], NDArray[np.uint8]]

# Name of the results folder, the preset, and whether the camera motion is given.
TRACKERS: tuple[tuple[str, str, bool], ...] = (
    ("botsort", "botsort", False),
    ("botsort+camera", "botsort", True),
    ("bytetrack+camera", "bytetrack", True),
    ("ocsort+camera", "ocsort", True),
    ("tracky+camera", "tracky", True),
)


def read_image(path: Path) -> NDArray[np.uint8]:
    """An image as ``[height, width, 3]`` ``uint8``."""
    from PIL import Image  # noqa: PLC0415 (Pillow is needed for the images only)

    return np.asarray(Image.open(path).convert("RGB"))


def run_sequence(
    folder: Path, images: Path, read: ImageReader = read_image
) -> tuple[dict[str, str], str]:
    """MOTChallenge rows of every tracker for one sequence, and a summary line.

    ``read`` gives the image of a path. The summary counts the frames after the first in
    which the camera did not measure a motion, and the median time of one camera update.
    """
    parser = configparser.ConfigParser()
    parser.read(folder / "seqinfo.ini")
    info = parser["Sequence"]
    # frame, id, left, top, width, height, score
    table: NDArray[np.float64] = np.loadtxt(
        folder / "det" / "det.txt", delimiter=",", usecols=range(7), ndmin=2
    )
    size = (float(info["imWidth"]), float(info["imHeight"]))
    # The sequence folder is named like MOT17-02-SDP; its frames are in MOT17-02-SDP.
    frames = images / f"{folder.name.rsplit('-', 1)[0]}-SDP" / "img1"
    trackers = {
        name: (tracky.Tracker(preset, fps=float(info["frameRate"]), image_size=size), camera)
        for name, preset, camera in TRACKERS
    }
    motion = tracky.CameraMotion()
    lines: dict[str, list[str]] = {name: [] for name in trackers}
    times: list[float] = []
    gave_up = 0
    count = int(info["seqLength"])
    for frame in range(1, count + 1):
        rows = table[table[:, 0] == frame]
        corner, extent, score = rows[:, 2:4], rows[:, 4:6], rows[:, 6]
        boxes = np.c_[corner, corner + extent]
        image = read(frames / f"{frame:06d}.jpg")
        start = time.perf_counter()
        matrix = motion.update(image, boxes=boxes)
        times.append(time.perf_counter() - start)
        if frame > 1 and not motion.ok:
            gave_up += 1
        for name, (tracker, camera) in trackers.items():
            tracks = tracker.update(boxes=boxes, scores=score, camera=matrix if camera else None)
            for track, (x1, y1, x2, y2) in zip(tracks.ids, tracks.boxes.tolist(), strict=True):
                lines[name].append(
                    f"{frame},{track},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,-1,-1,-1\n"
                )
    median = float(np.median(np.array(times) * 1e3))
    summary = (
        f"{folder.name}: camera gave up on {gave_up} of {count - 1} frames, "
        f"median {median:.2f} ms per update"
    )
    return {name: "".join(rows) for name, rows in lines.items()}, summary


def track(
    dataset: Path,
    images: Path,
    results: Path,
    detector: str,
    read: ImageReader = read_image,
) -> list[str]:
    """Write ``results/TRACKER/SEQUENCE.txt`` for every tracker and sequence of the detector.

    Returns one summary line per sequence.
    """
    sequences = sorted(
        path.parent
        for path in dataset.glob("*/seqinfo.ini")
        if path.parent.name.endswith(f"-{detector}")
    )
    if not sequences:
        raise SystemExit(f"no sequences for detector {detector!r} in {dataset}")
    summaries = []
    for sequence in sequences:
        rows, summary = run_sequence(sequence, images, read)
        summaries.append(summary)
        for name, text in rows.items():
            folder = results / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{sequence.name}.txt").write_text(text)
    return summaries


def main(argv: Sequence[str] | None = None) -> int:
    """Track every sequence of one detector and print a summary per sequence."""
    parser = argparse.ArgumentParser(prog="python -m benchmarks.camera_accuracy")
    parser.add_argument("images", type=Path, help="folder with the sequence images")
    parser.add_argument("dataset", type=Path, help="folder that holds the sequence folders")
    parser.add_argument("results", type=Path, help="folder for the tracks")
    parser.add_argument("--detector", required=True, help="sequences whose name ends in -DETECTOR")
    args = parser.parse_args(argv)
    for summary in track(args.dataset, args.images, args.results, args.detector):
        print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
