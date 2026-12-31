"""Plain NumPy versions of the pure steps of ``CameraMotion``.

They are written to be obvious, not fast, and they follow the same conventions as the
Rust code: pixel centres at integer coordinates, the edge repeated where a filter
reaches past it, and grey levels from ``(c0 + 2 c1 + c2) / 4`` for colour.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def shrink(image: NDArray[np.uint8], factor: int) -> FloatArray:
    """Mean of each ``factor`` by ``factor`` block, as grey levels. Leftovers are cut."""
    grey = image.astype(np.float64)
    if grey.ndim == 3:
        grey = (grey[..., 0] + 2 * grey[..., 1] + grey[..., 2]) / 4
    height, width = grey.shape[0] // factor, grey.shape[1] // factor
    blocks = grey[: height * factor, : width * factor].reshape(height, factor, width, factor)
    return np.asarray(blocks.mean(axis=(1, 3)), dtype=np.float64)


def pyramid_level(plane: FloatArray) -> FloatArray:
    """The next level down, with half the size.

    The kernel ``[1 4 6 4 1] / 16`` along the rows and then the columns, keeping every
    other pixel. An odd last row or column is left out, so the size is halved down.
    """
    height, width = plane.shape
    kernel = [1.0 / 16, 4.0 / 16, 6.0 / 16, 4.0 / 16, 1.0 / 16]
    padded = np.pad(plane, 2, mode="edge")
    rows = np.zeros((height, width + 4))
    for k, weight in enumerate(kernel):
        rows += weight * padded[k : k + height]
    blurred = np.zeros((height, width))
    for k, weight in enumerate(kernel):
        blurred += weight * rows[:, k : k + width]
    return blurred[: 2 * (height // 2) : 2, : 2 * (width // 2) : 2]


def gradients(plane: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Central differences ``(next - previous) / 2``, with the edge repeated."""
    padded = np.pad(plane, 1, mode="edge")
    dx = 0.5 * (padded[1:-1, 2:] - padded[1:-1, :-2])
    dy = 0.5 * (padded[2:, 1:-1] - padded[:-2, 1:-1])
    return dx, dy


def corner_score(plane: FloatArray, y: int, x: int) -> float:
    """The smaller eigenvalue of the gradient products over a 7 by 7 window.

    The window is centred on ``(y, x)``, which must be at least 3 pixels from the edge.
    """
    dx, dy = gradients(plane)
    window = (slice(y - 3, y + 4), slice(x - 3, x + 4))
    gxx = float(np.sum(dx[window] ** 2))
    gyy = float(np.sum(dy[window] ** 2))
    gxy = float(np.sum(dx[window] * dy[window]))
    return 0.5 * (gxx + gyy) - float(np.sqrt(0.25 * (gxx - gyy) ** 2 + gxy**2))


def least_squares(pairs: FloatArray) -> FloatArray:
    """The similarity ``[a, b, tx, ty]`` with the least squared error over ``pairs``.

    The model is ``x' = a x - b y + tx``, ``y' = b x + a y + ty``, and each row of
    ``pairs`` is start x, start y, end x, end y.

    Solved as one general least-squares problem, which is a different route from the
    closed form in Rust, so agreement checks both.
    """
    count = len(pairs)
    x, y, x_end, y_end = (pairs[:, k] for k in range(4))
    ones = np.ones(count)
    zeros = np.zeros(count)
    design = np.empty((2 * count, 4))
    design[0::2] = np.stack([x, -y, ones, zeros], axis=1)
    design[1::2] = np.stack([y, x, zeros, ones], axis=1)
    target = np.empty(2 * count)
    target[0::2] = x_end
    target[1::2] = y_end
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    return np.asarray(solution, dtype=np.float64)
