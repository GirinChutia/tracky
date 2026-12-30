"""Overlap of axis-aligned boxes given as ``x1, y1, x2, y2``.

Precondition for every function here: each box is finite and has positive width and
height. Invalid input is rejected earlier in the pipeline.
"""

import math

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


def centre(box: FloatArray) -> FloatArray:
    """The centre ``[x, y]`` of a ``[4]`` box."""
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], dtype=np.float64)


def bbsi(box_a: FloatArray, box_b: FloatArray) -> float:
    """The bounding box similarity index of two ``[4]`` boxes, 0 if they do not overlap.

    ``(IoU - sc + sh + sw) / 3``, with ``sw`` and ``sh`` how much the widths and heights
    agree relative to the overlap, and ``sc`` the distance between the centres relative
    to the box around both.
    """
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    ow = min(ax2, bx2) - max(ax1, bx1)
    oh = min(ay2, by2) - max(ay1, by1)
    if ow <= 0 or oh <= 0:
        return 0.0
    cw = max(ax2, bx2) - min(ax1, bx1)
    ch = max(ay2, by2) - min(ay1, by1)
    sw = ow / (ow + abs((ax2 - ax1) - (bx2 - bx1)))
    sh = oh / (oh + abs((ay2 - ay1) - (by2 - by1)))
    dx, dy = np.abs(centre(box_a) - centre(box_b))
    sc = float(dx + dy) / (cw + ch)
    return (iou(box_a, box_b) - sc + sh + sw) / 3


def bbsi_matrix(a: FloatArray, b: FloatArray) -> FloatArray:
    """BBSI of every box in ``a [N, 4]`` with every box in ``b [M, 4]``, as ``[N, M]``."""
    result = np.zeros((len(a), len(b)), dtype=np.float64)
    for i in range(len(a)):
        for j in range(len(b)):
            result[i, j] = bbsi(a[i], b[j])
    return result


def height_overlap(box_a: FloatArray, box_b: FloatArray) -> float:
    """Vertical overlap (HIoU) of two ``[4]`` boxes: their intersection over union along ``y``.

    Zero when they do not overlap vertically, clamped to 0 to 1.
    """
    ay1, ay2 = float(box_a[1]), float(box_a[3])
    by1, by2 = float(box_b[1]), float(box_b[3])
    intersection = max(0.0, min(ay2, by2) - max(ay1, by1))
    union = max(ay2, by2) - min(ay1, by1)
    if union <= 0.0:
        return 0.0
    return min(max(intersection / union, 0.0), 1.0)


def height_overlap_matrix(a: FloatArray, b: FloatArray) -> FloatArray:
    """Vertical overlap of every box in ``a [N, 4]`` with every box in ``b [M, 4]``."""
    result = np.zeros((len(a), len(b)), dtype=np.float64)
    for i in range(len(a)):
        for j in range(len(b)):
            result[i, j] = height_overlap(a[i], b[j])
    return result


def angle(u: FloatArray, v: FloatArray) -> float:
    """The angle between two directions ``[x, y]``, 0 to pi. 0 if either has length 0."""
    if not u.any() or not v.any():
        return 0.0
    cross = float(u[0] * v[1] - u[1] * v[0])
    dot = float(u[0] * v[0] + u[1] * v[1])
    return math.atan2(abs(cross), dot)
