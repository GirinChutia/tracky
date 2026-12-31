"""Run the YOLOX-X detector and write the boxes that every tracker gets.

Usage, after ``benchmarks.download``::

    python -m benchmarks.detect DATA mot17

Uses an NVIDIA GPU or the GPU of an Apple silicon Mac if there is one. Videos that already have
a detection file are skipped. The settings are those of the published results: 800 x 1440
input, scores from 0.01 and non-maximum suppression at an overlap of 0.7.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from benchmarks.datasets import DATASETS, Dataset, frame_paths, sequence_folders
from benchmarks.yolox import STRIDES, load

HEIGHT, WIDTH = 800, 1440
MIN_SCORE = 0.01
NMS_OVERLAP = 0.7
BATCH = 4


def best_device() -> str:
    """The fastest kind of device on this machine."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def anchors() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Grid position ``[N, 2]`` and stride ``[N, 1]`` of every prediction."""
    cells, strides = [], []
    for stride in STRIDES:
        ys, xs = np.mgrid[: HEIGHT // stride, : WIDTH // stride]
        cells.append(np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32))
        strides.append(np.full((xs.size, 1), stride, dtype=np.float32))
    return np.concatenate(cells), np.concatenate(strides)


def read(path: Path) -> tuple[NDArray[np.float32], float, tuple[int, int]]:
    """The padded RGB network input, its scale, and the image's width and height."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"cannot read {path}")
    height, width = image.shape[:2]
    scale = min(HEIGHT / height, WIDTH / width)
    size = int(width * scale), int(height * scale)
    padded = np.full((HEIGHT, WIDTH, 3), 114, dtype=np.uint8)
    padded[: size[1], : size[0]] = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    pixels = padded[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)), scale, (width, height)


def boxes(
    raw: NDArray[np.float32],
    cells: NDArray[np.float32],
    strides: NDArray[np.float32],
    scale: float,
    clip: tuple[int, int] | None,
) -> NDArray[np.float64]:
    """``[N, 5]`` left, top, width, height and score, best first."""
    scores = raw[:, 4] * raw[:, 5]
    keep = scores >= MIN_SCORE
    raw, scores, cells, strides = raw[keep], scores[keep], cells[keep], strides[keep]
    centers = (raw[:, :2] + cells) * strides
    sizes = np.exp(raw[:, 2:4]) * strides
    corners = np.concatenate([centers - sizes / 2, centers + sizes / 2], 1) / scale
    if clip is not None:
        corners[:, 0::2] = corners[:, 0::2].clip(0, clip[0] - 1)
        corners[:, 1::2] = corners[:, 1::2].clip(0, clip[1] - 1)
    found = np.concatenate([corners[:, :2], corners[:, 2:] - corners[:, :2]], 1)
    valid = (found[:, 2:] >= 0.1).all(1)
    found, scores = found[valid], scores[valid]
    if len(found) == 0:
        return np.empty((0, 5))
    kept = np.asarray(cv2.dnn.NMSBoxes(found.tolist(), scores.tolist(), 0.0, NMS_OVERLAP))
    kept = kept.reshape(-1)
    kept = kept[np.argsort(-scores[kept], kind="stable")]
    result: NDArray[np.float64] = np.c_[found[kept], scores[kept]].astype(np.float64)
    return result


def detect_sequence(
    model: torch.nn.Module, device: str, sequence: Path, target: Path, clip: bool
) -> int:
    """Write the detections of one video, and return its number of frames."""
    cells, strides = anchors()
    paths = frame_paths(sequence)
    lines = []
    half = device != "cpu"
    for start in range(0, len(paths), BATCH):
        inputs = [read(path) for path in paths[start : start + BATCH]]
        pixels = [item[0] for item in inputs]
        # The compiled network needs full batches.
        pixels += [pixels[-1]] * (BATCH - len(pixels))
        batch = torch.from_numpy(np.stack(pixels)).to(device)
        with torch.inference_mode():
            raw = model(batch.half() if half else batch).float().cpu().numpy()
        for offset, (_, scale, size) in enumerate(inputs):
            found = boxes(raw[offset], cells, strides, scale, size if clip else None)
            frame = int(paths[start + offset].stem)
            lines += [
                f"{frame},-1,{x:.2f},{y:.2f},{w:.2f},{h:.2f},{score:.6f},-1,-1,-1\n"
                for x, y, w, h, score in found.tolist()
            ]
    partial = target.with_suffix(".partial")
    partial.write_text("".join(lines))
    partial.replace(target)
    return len(paths)


def detect(dataset: Dataset, data: Path, device: str) -> None:
    """Write the missing detection files of one dataset."""
    folder = dataset.detections(data)
    folder.mkdir(parents=True, exist_ok=True)
    missing = [
        (sequence, folder / f"{sequence.name}.txt")
        for sequence in sequence_folders(dataset.root(data))
        if not (folder / f"{sequence.name}.txt").is_file()
    ]
    if missing:
        model = load(data / "weights" / dataset.weights, device)
        model = torch.compile(model.half()) if device != "cpu" else model
        for index, (sequence, target) in enumerate(missing, start=1):
            started = time.monotonic()
            frames = detect_sequence(model, device, sequence, target, dataset.clip)
            speed = frames / (time.monotonic() - started)
            print(
                f"{dataset.name} {index}/{len(missing)}: {sequence.name}, "
                f"{frames} frames at {speed:.1f} per second",
                flush=True,
            )
    print(f"{dataset.name}: detections are in {folder}")


def main(argv: Sequence[str] | None = None) -> int:
    """Detect in the chosen datasets."""
    parser = argparse.ArgumentParser(prog="python -m benchmarks.detect")
    parser.add_argument("data", type=Path, help="the folder given to benchmarks.download")
    parser.add_argument("datasets", nargs="+", choices=list(DATASETS))
    parser.add_argument("--device", default=None, help="cuda, mps or cpu")
    args = parser.parse_args(argv)
    device = args.device or best_device()
    print(f"Detecting on {device}", flush=True)
    for key in args.datasets:
        detect(DATASETS[key], args.data, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
