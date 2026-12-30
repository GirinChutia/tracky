"""Tests for the float64 oriented-box reference geometry and five-coordinate filter."""

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from reference.geometry import (
    align_oriented,
    bbsi_matrix,
    iou,
    iou_matrix,
    normalize_angle,
    oriented_aabb,
    oriented_bbsi_matrix,
    oriented_corners,
    oriented_iou,
    oriented_iou_matrix,
)
from reference.kalman import (
    angle_measurement_variance,
    initial_state_5,
    predict_5,
    update_5,
)

FloatArray = NDArray[np.float64]


def box(*values: float) -> FloatArray:
    return np.array(values, dtype=np.float64)


def random_oriented(rng: np.random.Generator, n: int, angle_spread: float = 1.5) -> FloatArray:
    out = np.zeros((n, 5), dtype=np.float64)
    out[:, :2] = rng.uniform(-30, 30, (n, 2))
    out[:, 2:4] = rng.uniform(5, 50, (n, 2))
    out[:, 4] = rng.uniform(-angle_spread, angle_spread, n)
    return out


def axis_box(cx: float, cy: float, w: float, h: float) -> FloatArray:
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float64)


def test_normalize_angle_range_and_wraparound() -> None:
    values = np.linspace(-12.0, 12.0, 2001)
    for value in values:
        wrapped = normalize_angle(float(value))
        assert -math.pi / 2 <= wrapped < math.pi / 2
        assert normalize_angle(wrapped) == pytest.approx(wrapped, abs=1e-14)
        assert normalize_angle(float(value) + math.pi) == pytest.approx(wrapped, abs=1e-13)


@pytest.mark.parametrize("target", [-1.5, -0.4, 0.0, 0.4, 1.5])
def test_align_oriented_innovation_and_swap(target: float) -> None:
    for angle in np.linspace(-math.pi, math.pi, 25):
        for w, h in [(10.0, 20.0), (30.0, 7.0)]:
            aw, ah, aligned = align_oriented(target, w, h, float(angle))
            assert -math.pi / 4 - 1e-12 <= aligned - target <= math.pi / 4 + 1e-12
            period = math.floor((target - float(angle)) / (math.pi / 2) + 0.5)
            if period % 2 == 0:
                assert (aw, ah) == (w, h)
            else:
                assert (aw, ah) == (h, w)
            assert aligned == pytest.approx(float(angle) + period * math.pi / 2, abs=1e-12)


def test_oriented_corners_and_aabb_at_angle_zero() -> None:
    cx, cy, w, h = 5.0, -3.0, 10.0, 20.0
    oriented = box(cx, cy, w, h, 0.0)
    corners = oriented_corners(oriented)
    expected = np.array(
        [
            [cx - w / 2, cy - h / 2],
            [cx + w / 2, cy - h / 2],
            [cx + w / 2, cy + h / 2],
            [cx - w / 2, cy + h / 2],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(corners, expected, atol=1e-14)
    np.testing.assert_allclose(oriented_aabb(oriented), axis_box(cx, cy, w, h), atol=1e-14)


def test_oriented_iou_matches_axis_aligned_at_angle_zero() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        ax, ay = rng.uniform(-20, 20, 2)
        aw, ah, bx, by, bw, bh = rng.uniform(5, 50, 6)
        a_axis = axis_box(ax, ay, aw, ah)
        b_axis = axis_box(bx, by, bw, bh)
        expected = iou(a_axis, b_axis)
        got = oriented_iou(box(ax, ay, aw, ah, 0.0), box(bx, by, bw, bh, 0.0))
        assert got == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0, 0, 2, 2, 0.0), (0, 0, 2, 2, 0.0), 1.0),
        ((0, 0, 2, 2, 0.3), (0, 0, 2, 2, 0.3 + math.pi), 1.0),
        ((0, 0, 2, 4, 0.3), (0, 0, 4, 2, 0.3 + math.pi / 2), 1.0),
        ((0, 0, 2, 2, 0.0), (2, 0, 2, 2, 0.0), 0.0),
        ((0, 0, 2, 2, 0.0), (5, 5, 2, 2, 0.0), 0.0),
        ((0, 0, 2, 2, -math.pi / 2 + 1e-9), (0, 0, 2, 2, math.pi / 2 - 1e-9), 1.0),
    ],
)
def test_oriented_iou_invariants(
    a: tuple[float, ...], b: tuple[float, ...], expected: float
) -> None:
    assert oriented_iou(box(*a), box(*b)) == pytest.approx(expected, abs=1e-7)
    assert oriented_iou(box(*b), box(*a)) == pytest.approx(expected, abs=1e-7)


def test_oriented_iou_matrix_and_buffer() -> None:
    rng = np.random.default_rng(1)
    a = random_oriented(rng, 8)
    b = random_oriented(rng, 6)
    matrix = oriented_iou_matrix(a, b)
    assert matrix.shape == (8, 6)
    assert matrix.dtype == np.float64
    assert matrix[3, 4] == oriented_iou(a[3], b[4])
    assert np.all((matrix >= 0) & (matrix <= 1))
    assert np.any(matrix > 0)
    np.testing.assert_allclose(matrix, oriented_iou_matrix(b, a).T, atol=1e-13)

    # Buffered axis-aligned IoU agrees with the axis-aligned reference.
    a_axis = np.zeros((5, 4), dtype=np.float64)
    b_axis = np.zeros((5, 4), dtype=np.float64)
    a_axis[:, :2] = rng.uniform(-20, 20, (5, 2))
    a_axis[:, 2:] = a_axis[:, :2] + rng.uniform(5, 30, (5, 2))
    b_axis[:, :2] = rng.uniform(-20, 20, (5, 2))
    b_axis[:, 2:] = b_axis[:, :2] + rng.uniform(5, 30, (5, 2))
    for buffer in (0.0, 0.3):
        flat_a = np.zeros((5, 5), dtype=np.float64)
        flat_b = np.zeros((5, 5), dtype=np.float64)
        for i in range(5):
            flat_a[i] = [
                (a_axis[i, 0] + a_axis[i, 2]) / 2,
                (a_axis[i, 1] + a_axis[i, 3]) / 2,
                a_axis[i, 2] - a_axis[i, 0],
                a_axis[i, 3] - a_axis[i, 1],
                0.0,
            ]
            flat_b[i] = [
                (b_axis[i, 0] + b_axis[i, 2]) / 2,
                (b_axis[i, 1] + b_axis[i, 3]) / 2,
                b_axis[i, 2] - b_axis[i, 0],
                b_axis[i, 3] - b_axis[i, 1],
                0.0,
            ]
        np.testing.assert_allclose(
            oriented_iou_matrix(flat_a, flat_b, buffer),
            iou_matrix(a_axis, b_axis, buffer),
            atol=1e-12,
        )


def test_oriented_bbsi_reduces_to_axis_aligned_and_is_symmetric() -> None:
    rng = np.random.default_rng(2)
    a = random_oriented(rng, 7, angle_spread=0.0)
    b = random_oriented(rng, 5, angle_spread=0.0)
    flat_a = np.zeros((7, 4), dtype=np.float64)
    flat_b = np.zeros((5, 4), dtype=np.float64)
    for i in range(7):
        flat_a[i] = axis_box(a[i, 0], a[i, 1], a[i, 2], a[i, 3])
    for j in range(5):
        flat_b[j] = axis_box(b[j, 0], b[j, 1], b[j, 2], b[j, 3])
    np.testing.assert_allclose(oriented_bbsi_matrix(a, b), bbsi_matrix(flat_a, flat_b), atol=1e-12)
    np.testing.assert_allclose(oriented_bbsi_matrix(a, b), oriented_bbsi_matrix(b, a).T, atol=1e-12)


def test_five_coordinate_filter_helpers() -> None:
    rng = np.random.default_rng(3)
    for _ in range(50):
        z = rng.uniform(0, 100, 5)
        var_pos = rng.uniform(0.1, 2, 5)
        var_vel = rng.uniform(1, 10, 5)
        q_pos = rng.uniform(0.01, 0.5, 5)
        q_vel = rng.uniform(0.01, 1, 5)
        r = rng.uniform(0.1, 2, 5)
        x, p = initial_state_5(z, var_pos, var_vel)
        assert x.shape == (10,)
        assert p.shape == (10, 10)
        dt1, dt2 = rng.uniform(0, 1, 2)
        x2, p2 = predict_5(*predict_5(x, p, dt1, q_pos, q_vel), dt2, q_pos, q_vel)
        x1, p1 = predict_5(x, p, dt1 + dt2, q_pos, q_vel)
        np.testing.assert_allclose(x2, x1, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(p2, p1, rtol=1e-12, atol=1e-10)
        measured = z + rng.normal(0, 1, 5)
        updated, p_updated = update_5(x, p, measured, r)
        assert updated.shape == (10,)
        np.testing.assert_allclose(p_updated, p_updated.T, atol=1e-12)
        assert np.linalg.eigvalsh(p_updated).min() > -1e-12
    assert angle_measurement_variance(0.25) == 0.25
    assert angle_measurement_variance(0.25, 2.0) == 0.5
