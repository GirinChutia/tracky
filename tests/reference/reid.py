"""A plain NumPy version of ``tracky.reid.crops``, written to be obvious, not fast.

It follows the same rules as the Rust code: pixel ``i`` covers ``[i, i + 1)``, boxes are
clipped to the image, and the weights come from a triangle of radius ``max(1, scale)``
around each output pixel's centre. Unlike the Rust code, it visits every input pixel
near the sample and sums the weights itself, so it shares no table logic with it.
"""

import math

import numpy as np
from numpy.typing import NDArray


def axis_weights(start: float, end: float, count: int, length: int) -> list[dict[int, float]]:
    """For each output pixel along one axis, the weight of each input pixel.

    Input indices past the edge are folded onto the edge pixel, and the weights of each
    output pixel sum to 1.
    """
    scale = (end - start) / count
    radius = max(1.0, scale)
    result: list[dict[int, float]] = []
    for j in range(count):
        centre = start + (j + 0.5) * scale
        raw: dict[int, float] = {}
        for i in range(math.floor(centre - radius) - 1, math.floor(centre + radius) + 2):
            weight = max(0.0, 1.0 - abs(i + 0.5 - centre) / radius)
            if weight > 0:
                folded = min(max(i, 0), length - 1)
                raw[folded] = raw.get(folded, 0.0) + weight
        total = sum(raw.values())
        result.append({index: weight / total for index, weight in raw.items()})
    return result


def crops(
    image: NDArray[np.uint8], boxes: NDArray[np.float64], height: int, width: int
) -> NDArray[np.float64]:
    """Crops as float64 grey levels, ``[N, height, width, 3]``, before rounding."""
    image_height, image_width = image.shape[:2]
    out = np.zeros((len(boxes), height, width, 3))
    for n, (x1, y1, x2, y2) in enumerate(boxes):
        left, right = max(x1, 0.0), min(x2, float(image_width))
        top, bottom = max(y1, 0.0), min(y2, float(image_height))
        if right <= left or bottom <= top:
            continue
        columns = axis_weights(left, right, width, image_width)
        rows = axis_weights(top, bottom, height, image_height)
        for jy, row_weights in enumerate(rows):
            for jx, column_weights in enumerate(columns):
                for iy, wy in row_weights.items():
                    for ix, wx in column_weights.items():
                        out[n, jy, jx] += wy * wx * image[iy, ix].astype(np.float64)
    return out
