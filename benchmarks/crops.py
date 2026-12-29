"""Speed of ``tracky.reid.crops``: ``python -m benchmarks.crops``.

Times 50 crops from a 1920 x 1080 RGB image, at 256 by 128 (height by width), on one
thread. The boxes are random and shaped like people: about 0.4 as wide as tall, 120 to
420 pixels tall. A second set has boxes of about a quarter of the frame. Prints the
median and 99th percentile of one call. The run takes under 30 seconds.
"""

import sys
import time
from typing import Any

from benchmarks.threads import force_single_thread

# Set before NumPy loads, so that its libraries also use one thread.
force_single_thread()

import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402

from tracky import reid  # noqa: E402

Array = npt.NDArray[Any]
HEIGHT, WIDTH = 1080, 1920
SIZE = (256, 128)
BOXES = 50
CALLS = 200


def people(rng: np.random.Generator) -> Array:
    """Random person-sized boxes, ``[BOXES, 4]``, inside the frame."""
    tall = rng.uniform(120, 420, BOXES)
    wide = 0.4 * tall * rng.uniform(0.8, 1.2, BOXES)
    x1 = rng.uniform(0, WIDTH - wide)
    y1 = rng.uniform(0, HEIGHT - tall)
    return np.asarray(np.c_[x1, y1, x1 + wide, y1 + tall])


def large(rng: np.random.Generator) -> Array:
    """Random boxes of about a quarter of the frame each, ``[BOXES, 4]``."""
    wide = rng.uniform(800, 1000, BOXES)
    tall = rng.uniform(500, 600, BOXES)
    x1 = rng.uniform(0, WIDTH - wide)
    y1 = rng.uniform(0, HEIGHT - tall)
    return np.asarray(np.c_[x1, y1, x1 + wide, y1 + tall])


def timing(boxes: Array, image: npt.NDArray[np.uint8]) -> tuple[float, float]:
    """Median and 99th percentile of one call, in milliseconds."""
    reid.crops(image, boxes, SIZE)
    times = []
    for _ in range(CALLS):
        start = time.perf_counter()
        reid.crops(image, boxes, SIZE)
        times.append(time.perf_counter() - start)
    values = np.array(times) * 1e3
    return float(np.median(values)), float(np.percentile(values, 99))


def main() -> int:
    """Print the timings for person-sized and large boxes."""
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    for name, make in (("person-sized", people), ("large", large)):
        median, p99 = timing(make(rng), image)
        print(
            f"{BOXES} {name} crops, {SIZE[0]} by {SIZE[1]} from 1920 x 1080: "
            f"median {median:.2f} ms, p99 {p99:.2f} ms"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
