"""Overlap of axis-aligned boxes given as ``x1, y1, x2, y2``.

Precondition for every function here: each box is finite and has positive width and
height. Invalid input is rejected earlier in the pipeline.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _enlarge(box: FloatArray, buffer: float) -> FloatArray:
    """Grow a ``[4]`` box by ``buffer`` times its own width or height on each side."""
    x1, y1, x2, y2 = box
    dx = buffer * (x2 - x1)
    dy = buffer * (y2 - y1)
    return np.array([x1 - dx, y1 - dy, x2 + dx, y2 + dy], dtype=np.float64)


def iou(box_a: FloatArray, box_b: FloatArray) -> float:
    """Intersection over union of two ``[4]`` boxes. Touching boxes give 0."""
    width = max(0.0, float(min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])))
    height = max(0.0, float(min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])))
    intersection = width * height
    area_a = float((box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = float((box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return intersection / (area_a + area_b - intersection)


def iou_matrix(a: FloatArray, b: FloatArray, buffer: float = 0.0) -> FloatArray:
    """IoU of every box in ``a [N, 4]`` with every box in ``b [M, 4]``, as ``[N, M]``.

    ``buffer`` enlarges every box by that fraction of its own width and height on each
    side before comparing.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    result = np.zeros((len(a), len(b)), dtype=np.float64)
    for i in range(len(a)):
        for j in range(len(b)):
            result[i, j] = iou(_enlarge(a[i], buffer), _enlarge(b[j], buffer))
    return result
