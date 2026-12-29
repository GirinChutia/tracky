"""Speed and accuracy of ``CameraMotion``: ``python -m benchmarks.camera_motion``.

Prints the median and 99th percentile time of one update at 1280 x 720 and at
1920 x 1080 with three channels, on one thread, and the share of random synthetic
warps that land within 0.5 px at the frame corners. The run takes under 30 seconds.
"""

import sys
import time
from functools import cache
from typing import Any

from benchmarks.threads import force_single_thread

# Set before NumPy loads, so that its libraries also use one thread.
force_single_thread()

import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402

from tracky import CameraMotion  # noqa: E402

Array = npt.NDArray[Any]
SIZES = [(720, 1280), (1080, 1920)]
TIMING_FRAMES = 60
WARPS = 20
ACCURACY_PX = 0.5


@cache
def texture(height: int, width: int) -> tuple[npt.NDArray[np.float32], int]:
    """A 1/f textured canvas with a margin of an eighth of the width on each side."""
    margin = width // 8
    rows, columns = height + 2 * margin, width + 2 * margin
    rng = np.random.default_rng(7)
    fy = np.fft.fftfreq(rows)[:, None]
    fx = np.fft.fftfreq(columns)[None, :]
    amplitude = 1.0 / np.maximum(np.hypot(fx, fy), 1.0 / max(rows, columns))
    out = np.empty((rows, columns, 3))
    for channel in range(3):
        spectrum = amplitude * (
            rng.standard_normal((rows, columns)) + 1j * rng.standard_normal((rows, columns))
        )
        out[..., channel] = np.fft.ifft2(spectrum).real
    out = (out - out.mean()) / out.std()
    return np.clip(np.rint(128 + 45 * out), 0, 255).astype(np.float32), margin


def warp(
    height: int, width: int, matrix: Array, rng: np.random.Generator
) -> tuple[Array, Array, Array, Array]:
    """Two frames and the boxes of the objects in each.

    The first frame is from the texture, and the second has the texture moved by
    ``matrix``. Objects cover a fifth of the frame and move by their own offsets. Noise
    of 3 grey levels goes in both frames. Bilinear sampling, written here.
    """
    image, margin = texture(height, width)
    first = image[margin : margin + height, margin : margin + width].astype(np.float64)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    inverse = np.linalg.inv(matrix[:, :2])
    dx = xs - matrix[0, 2]
    dy = ys - matrix[1, 2]
    x = inverse[0, 0] * dx + inverse[0, 1] * dy + margin
    y = inverse[1, 0] * dx + inverse[1, 1] * dy + margin
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    top = (1 - fx) * image[y0, x0] + fx * image[y0, x0 + 1]
    bottom = (1 - fx) * image[y0 + 1, x0] + fx * image[y0 + 1, x0 + 1]
    second = (1 - fy) * top + fy * bottom
    boxes_1: list[list[float]] = []
    boxes_2: list[list[float]] = []
    covered = 0.0
    while covered < 0.2 * height * width:
        box_w = int(rng.uniform(0.08, 0.2) * width)
        box_h = int(rng.uniform(0.12, 0.3) * height)
        x1 = int(rng.integers(0, width - box_w))
        y1 = int(rng.integers(0, height - box_h))
        x2 = int(np.clip(x1 + rng.integers(-60, 61), 0, width - box_w))
        y2 = int(np.clip(y1 + rng.integers(-60, 61), 0, height - box_h))
        first[y1 : y1 + box_h, x1 : x1 + box_w] = image[
            margin + y1 + 37 : margin + y1 + 37 + box_h, margin + x1 + 23 : margin + x1 + 23 + box_w
        ]
        second[y2 : y2 + box_h, x2 : x2 + box_w] = image[
            margin + y2 + 13 : margin + y2 + 13 + box_h, margin + x2 + 61 : margin + x2 + 61 + box_w
        ]
        boxes_1.append([x1, y1, x1 + box_w, y1 + box_h])
        boxes_2.append([x2, y2, x2 + box_w, y2 + box_h])
        covered += box_w * box_h

    def noisy(frame: Array) -> npt.NDArray[np.uint8]:
        grey: npt.NDArray[np.uint8] = np.clip(
            np.rint(frame + rng.normal(0, 3.0, frame.shape)), 0, 255
        ).astype(np.uint8)
        return grey

    return noisy(first), noisy(second), np.array(boxes_1), np.array(boxes_2)


def random_motion(height: int, width: int, rng: np.random.Generator) -> Array:
    """A random motion about the centre of the frame.

    A shift of up to 5 % of the width, a zoom within 5 % and a turn within 3 degrees.
    """
    limit = 0.05 * width
    shift = rng.uniform(-limit, limit, 2)
    zoom = 1 + rng.uniform(-0.05, 0.05)
    angle = np.deg2rad(rng.uniform(-3, 3))
    linear = zoom * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    centre = np.array([(width - 1) / 2, (height - 1) / 2])
    matrix: npt.NDArray[np.float64] = np.column_stack([linear, centre + shift - linear @ centre])
    return matrix


def corner_error(estimate: Array, matrix: Array, height: int, width: int) -> float:
    """The largest distance, in pixels, at the four corners of the frame."""
    corners = np.array([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]], float)
    truth = corners @ matrix[:, :2].T + matrix[:, 2]
    found = corners @ estimate[:, :2].T + estimate[:, 2]
    return float(np.abs(truth - found).max())


def timing(height: int, width: int) -> tuple[float, float]:
    """Median and 99th percentile of one update, in milliseconds, over a drifting video."""
    image, margin = texture(height, width)
    frames = [
        np.ascontiguousarray(
            image[
                margin + k % 7 : margin + k % 7 + height,
                margin + 2 * (k % 5) : margin + 2 * (k % 5) + width,
            ].astype(np.uint8)
        )
        for k in range(TIMING_FRAMES + 2)
    ]
    camera = CameraMotion()
    camera.update(frames[0])
    camera.update(frames[1])
    times = []
    for frame in frames[2:]:
        start = time.perf_counter()
        camera.update(frame)
        times.append(time.perf_counter() - start)
    values = np.array(times) * 1e3
    return float(np.median(values)), float(np.percentile(values, 99))


def accuracy(height: int, width: int) -> tuple[int, int]:
    """How many random warps, out of ``WARPS``, land within 0.5 px; and ``WARPS``."""
    within = 0
    for seed in range(WARPS):
        rng = np.random.default_rng(100 + seed)
        matrix = random_motion(height, width, rng)
        first, second, boxes_1, boxes_2 = warp(height, width, matrix, rng)
        camera = CameraMotion()
        camera.update(first, boxes=boxes_1)
        found = camera.update(second, boxes=boxes_2)
        within += corner_error(found, matrix, height, width) <= ACCURACY_PX
    return within, WARPS


def main() -> int:
    """Print the timing and the accuracy share."""
    start = time.perf_counter()
    for height, width in SIZES:
        median, p99 = timing(height, width)
        print(f"{width} x {height}, 3 channels: median {median:.2f} ms, p99 {p99:.2f} ms")
    within, total = accuracy(1080, 1920)
    print(f"random warps within {ACCURACY_PX} px at 1920 x 1080: {within} of {total}")
    print(f"took {time.perf_counter() - start:.1f} s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
