"""Tests for the reference overlap."""

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from reference.geometry import angle, bbsi, bbsi_matrix, centre, iou, iou_matrix


def box(*values: float) -> NDArray[np.float64]:
    return np.array(values, dtype=np.float64)


def random_boxes(rng: np.random.Generator, n: int) -> NDArray[np.float64]:
    corner = rng.uniform(-50, 50, (n, 2))
    return np.hstack([corner, corner + rng.uniform(1, 60, (n, 2))])


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0, 0, 2, 2), (1, 1, 3, 3), 1 / 7),  # intersection 1, union 7
        ((0, 0, 4, 2), (2, 0, 6, 2), 1 / 3),  # intersection 4, union 12
        ((0, 0, 10, 10), (2, 3, 4, 8), 0.1),  # contained: 10 / 100
        ((0, 0, 2, 2), (0, 0, 2, 2), 1.0),
        ((0, 0, 1, 1), (5, 5, 6, 6), 0.0),
        ((0, 0, 1, 1), (1, 0, 2, 1), 0.0),  # shared edge
        ((0, 0, 1, 1), (1, 1, 2, 2), 0.0),  # shared corner
        ((0, 0, 1, 1), (0, 3, 1, 4), 0.0),  # overlap in x only
    ],
)
def test_hand_worked(a: tuple[float, ...], b: tuple[float, ...], expected: float) -> None:
    assert iou(box(*a), box(*b)) == pytest.approx(expected, abs=1e-15)
    assert iou(box(*b), box(*a)) == pytest.approx(expected, abs=1e-15)


def test_matrix_layout_symmetry_and_range() -> None:
    rng = np.random.default_rng(0)
    a, b = random_boxes(rng, 20), random_boxes(rng, 13)
    result = iou_matrix(a, b)
    assert result.shape == (20, 13)
    assert result.dtype == np.float64
    assert result[3, 7] == iou(a[3], b[7])
    np.testing.assert_allclose(result, iou_matrix(b, a).T, rtol=1e-15)
    assert np.all((result >= 0) & (result <= 1))
    assert np.any(result > 0)
    np.testing.assert_allclose(np.diag(iou_matrix(a, a)), 1.0)


@pytest.mark.parametrize("buffer", [0.0, 0.3])
def test_invariant_to_shift_and_scale(buffer: float) -> None:
    rng = np.random.default_rng(1)
    a, b = random_boxes(rng, 15), random_boxes(rng, 15)
    expected = iou_matrix(a, b, buffer)
    shift = np.array([123.0, -45.0, 123.0, -45.0])
    np.testing.assert_allclose(iou_matrix(a + shift, b + shift, buffer), expected, atol=1e-12)
    np.testing.assert_allclose(iou_matrix(a * 7.5, b * 7.5, buffer), expected, atol=1e-12)


def test_buffer_by_hand() -> None:
    # Buffer 0.5 turns [0,0,2,4] into [-1,-2,3,6] and [3,0,5,4] into [2,-2,6,6].
    # Intersection 1 * 8 = 8, union 32 + 32 - 8 = 56.
    a, b = box(0, 0, 2, 4)[None], box(3, 0, 5, 4)[None]
    assert iou_matrix(a, b)[0, 0] == 0
    assert iou_matrix(a, b, buffer=0.5)[0, 0] == pytest.approx(1 / 7)


def test_buffer_uses_each_boxs_own_size() -> None:
    # Buffer 0.5 turns [0,0,2,2] into [-1,-1,3,3] and [4,0,10,2] into [1,-1,13,3].
    # Intersection 2 * 4 = 8, union 16 + 48 - 8 = 56.
    a, b = box(0, 0, 2, 2)[None], box(4, 0, 10, 2)[None]
    assert iou_matrix(a, b, buffer=0.5)[0, 0] == pytest.approx(1 / 7)


def test_inputs_are_not_modified() -> None:
    a = box(0, 0, 2, 2)[None]
    iou_matrix(a, a, buffer=1.0)
    np.testing.assert_array_equal(a, [[0, 0, 2, 2]])


@pytest.mark.parametrize(("n", "m"), [(0, 3), (3, 0), (0, 0)])
def test_empty(n: int, m: int) -> None:
    rng = np.random.default_rng(2)
    assert iou_matrix(random_boxes(rng, n), random_boxes(rng, m)).shape == (n, m)


def test_centre() -> None:
    np.testing.assert_array_equal(centre(box(2, 3, 10, 5)), [6, 4])


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        # IoU 8 / 32. Overlap 2 x 4, widths 4 and 6, heights 4 and 4, so sw = 2 / (2 + 2)
        # and sh = 4 / (4 + 0). Centres (2, 2) and (5, 2), around 8 x 4: sc = 3 / 12.
        ((0, 0, 4, 4), (2, 0, 8, 4), (0.25 - 0.25 + 1 + 0.5) / 3),
        # The same turned by 90 degrees: width and height swap roles.
        ((0, 0, 4, 4), (0, 2, 4, 8), (0.25 - 0.25 + 0.5 + 1) / 3),
        # Contained and centred: IoU 4 / 16, sc 0, overlap 2 x 2, sw = sh = 2 / 4.
        ((0, 0, 4, 4), (1, 1, 3, 3), (0.25 + 0.5 + 0.5) / 3),
        ((0, 0, 4, 4), (0, 0, 4, 4), 1.0),
        ((0, 0, 4, 4), (4, 0, 8, 4), 0.0),  # shared edge
        ((0, 0, 4, 4), (9, 9, 12, 12), 0.0),
    ],
)
def test_bbsi_by_hand(a: tuple[float, ...], b: tuple[float, ...], expected: float) -> None:
    assert bbsi(box(*a), box(*b)) == pytest.approx(expected, abs=1e-15)
    assert bbsi(box(*b), box(*a)) == pytest.approx(expected, abs=1e-15)


def test_bbsi_matrix_layout() -> None:
    rng = np.random.default_rng(3)
    a, b = random_boxes(rng, 6), random_boxes(rng, 4)
    result = bbsi_matrix(a, b)
    assert result.shape == (6, 4)
    assert result[5, 2] == bbsi(a[5], b[2])
    assert bbsi_matrix(a[:0], b).shape == (0, 4)


@pytest.mark.parametrize(
    ("u", "v", "expected"),
    [
        ((1, 0), (5, 0), 0),
        ((1, 0), (-2, 0), math.pi),
        ((1, 0), (0, 3), math.pi / 2),
        ((1, 0), (0, -3), math.pi / 2),
        ((1, 0), (1, 1), math.pi / 4),
        ((0, 0), (1, 1), 0),
        ((1, 1), (0, 0), 0),
    ],
)
def test_angle(u: tuple[float, float], v: tuple[float, float], expected: float) -> None:
    assert angle(box(*u), box(*v)) == pytest.approx(expected, abs=1e-15)
