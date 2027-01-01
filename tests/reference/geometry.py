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


def normalize_angle(a: float) -> float:
    """Normalize ``a`` in radians into ``[-pi/2, pi/2)``."""
    wrapped = ((float(a) + math.pi / 2) % math.pi) - math.pi / 2
    if wrapped >= math.pi / 2:
        wrapped = -math.pi / 2
    return wrapped


def align_oriented(
    target_angle: float, w: float, h: float, angle: float
) -> tuple[float, float, float]:
    """Align ``(w, h, angle)`` to the continuous ``target_angle``.

    Returns ``(w, h, aligned_angle)``, swapping width and height on every odd quarter
    turn so the angle innovation lies in ``[-pi/4, pi/4]``.
    """
    k = math.floor((float(target_angle) - float(angle)) / (math.pi / 2) + 0.5)
    aligned = float(angle) + k * (math.pi / 2)
    if k % 2 != 0:
        return float(h), float(w), aligned
    return float(w), float(h), aligned


def oriented_corners(box: FloatArray) -> FloatArray:
    """The four corners of an oriented ``[cx, cy, w, h, angle]`` box, shape ``[4, 2]``."""
    cx, cy, w, h, angle = (float(v) for v in box)
    sin, cos = math.sin(angle), math.cos(angle)
    ux, uy = 0.5 * w * cos, -0.5 * w * sin
    vx, vy = 0.5 * h * sin, 0.5 * h * cos
    return np.array(
        [
            [cx - ux - vx, cy - uy - vy],
            [cx + ux - vx, cy + uy - vy],
            [cx + ux + vx, cy + uy + vy],
            [cx - ux + vx, cy - uy + vy],
        ],
        dtype=np.float64,
    )


def oriented_aabb(box: FloatArray) -> FloatArray:
    """Axis-aligned bounds ``[x1, y1, x2, y2]`` of an oriented box."""
    cx, cy, w, h, angle = (float(v) for v in box)
    cos, sin = math.cos(angle), math.sin(angle)
    hx = 0.5 * (w * abs(cos) + h * abs(sin))
    hy = 0.5 * (w * abs(sin) + h * abs(cos))
    return np.array([cx - hx, cy - hy, cx + hx, cy + hy], dtype=np.float64)


def _enlarge_oriented(box: FloatArray, buffer: float) -> FloatArray:
    scale = 1.0 + 2.0 * buffer
    out = np.asarray(box, dtype=np.float64).copy()
    out[2] *= scale
    out[3] *= scale
    return out


def _points_of(box: FloatArray, origin: FloatArray) -> list[tuple[float, float]]:
    corners = oriented_corners(box)
    return [(float(row[0]) - float(origin[0]), float(row[1]) - float(origin[1])) for row in corners]


def _clip_convex(
    subject: list[tuple[float, float]], clipper: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    output = subject
    for i in range(len(clipper)):
        if not output:
            break
        start = clipper[i]
        end = clipper[(i + 1) % len(clipper)]
        ex = end[0] - start[0]
        ey = end[1] - start[1]
        source = output
        output = []
        prev = source[-1]
        d_prev = ex * (prev[1] - start[1]) - ey * (prev[0] - start[0])
        prev_in = d_prev >= 0.0
        for cur in source:
            d_cur = ex * (cur[1] - start[1]) - ey * (cur[0] - start[0])
            cur_in = d_cur >= 0.0
            if prev_in != cur_in and d_prev != 0.0 and d_cur != 0.0:
                t = d_prev / (d_prev - d_cur)
                output.append(
                    (
                        prev[0] + t * (cur[0] - prev[0]),
                        prev[1] + t * (cur[1] - prev[1]),
                    )
                )
            if cur_in:
                output.append(cur)
            prev = cur
            d_prev = d_cur
            prev_in = cur_in
    return output


def _polygon_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    twice = 0.0
    for i, point in enumerate(points):
        nxt = points[(i + 1) % len(points)]
        twice += point[0] * nxt[1] - point[1] * nxt[0]
    return 0.5 * abs(twice)


def _oriented_intersection(a: FloatArray, b: FloatArray) -> list[tuple[float, float]]:
    origin = np.array([a[0], a[1]], dtype=np.float64)
    return _clip_convex(_points_of(a, origin), _points_of(b, origin))


def oriented_iou(a: FloatArray, b: FloatArray, buffer: float = 0.0) -> float:
    """Exact intersection over union of two ``[cx, cy, w, h, angle]`` boxes."""
    box_a = _enlarge_oriented(a, buffer) if buffer > 0.0 else np.asarray(a, dtype=np.float64)
    box_b = _enlarge_oriented(b, buffer) if buffer > 0.0 else np.asarray(b, dtype=np.float64)
    polygon = _oriented_intersection(box_a, box_b)
    inter = _polygon_area(polygon)
    if inter <= 0.0:
        return 0.0
    union = float(box_a[2] * box_a[3] + box_b[2] * box_b[3] - inter)
    return min(max(inter / union, 0.0), 1.0) if union > 0.0 else 0.0


def oriented_iou_matrix(tracks: FloatArray, dets: FloatArray, buffer: float = 0.0) -> FloatArray:
    """IoU of every oriented box in ``tracks [N, 5]`` with ``dets [M, 5]``."""
    a = np.asarray(tracks, dtype=np.float64)
    b = np.asarray(dets, dtype=np.float64)
    result = np.zeros((len(a), len(b)), dtype=np.float64)
    for i in range(len(a)):
        for j in range(len(b)):
            result[i, j] = oriented_iou(a[i], b[j], buffer)
    return result


def _oriented_bbsi(box_a: FloatArray, box_b: FloatArray) -> float:
    polygon = _oriented_intersection(box_a, box_b)
    inter = _polygon_area(polygon)
    if inter <= 0.0:
        return 0.0
    union = float(box_a[2] * box_a[3] + box_b[2] * box_b[3] - inter)
    iou_value = min(max(inter / union, 0.0), 1.0) if union > 0.0 else 0.0
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    ow = max(xs) - min(xs)
    oh = max(ys) - min(ys)
    aabb_a = oriented_aabb(box_a)
    aabb_b = oriented_aabb(box_b)
    cw = float(max(aabb_a[2], aabb_b[2]) - min(aabb_a[0], aabb_b[0]))
    ch = float(max(aabb_a[3], aabb_b[3]) - min(aabb_a[1], aabb_b[1]))
    sw = ow / (ow + abs(float(box_a[2]) - float(box_b[2])))
    sh = oh / (oh + abs(float(box_a[3]) - float(box_b[3])))
    apart = abs(float(box_a[0]) - float(box_b[0])) + abs(float(box_a[1]) - float(box_b[1]))
    return (iou_value - apart / (cw + ch) + sh + sw) / 3.0


def oriented_bbsi_matrix(tracks: FloatArray, dets: FloatArray) -> FloatArray:
    """Oriented BBSI of every box in ``tracks [N, 5]`` with ``dets [M, 5]``."""
    a = np.asarray(tracks, dtype=np.float64)
    b = np.asarray(dets, dtype=np.float64)
    result = np.zeros((len(a), len(b)), dtype=np.float64)
    for i in range(len(a)):
        for j in range(len(b)):
            result[i, j] = _oriented_bbsi(a[i], b[j])
    return result
