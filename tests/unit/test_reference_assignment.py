"""Tests for the reference matching."""

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from reference.assignment import best_matching, best_total_brute_force, total_gain

Array = NDArray[np.float64]


def check(gain: Array, expected_total: float) -> None:
    pairs = best_matching(gain)
    assert pairs.dtype == np.int64
    assert pairs.ndim == 2
    assert pairs.shape[1] == 2
    rows, columns = pairs[:, 0].tolist(), pairs[:, 1].tolist()
    assert rows == sorted(set(rows))  # sorted by row, none repeated
    assert len(set(columns)) == len(columns)
    assert all(gain[i, j] > 0 for i, j in zip(rows, columns, strict=True))
    assert total_gain(gain, pairs) == pytest.approx(expected_total, rel=1e-12, abs=1e-12)


def random_gain(rng: np.random.Generator, shape: tuple[int, int], kind: str) -> Array:
    if kind == "mixed":
        return rng.uniform(-1, 1, shape)
    if kind == "tied":
        return rng.integers(-2, 4, shape).astype(np.float64)
    if kind == "sparse":
        return np.where(rng.random(shape) < 0.2, rng.random(shape), 0.0)
    assert kind == "positive"
    return rng.random(shape)


KINDS = ["mixed", "tied", "sparse", "positive"]


@pytest.mark.parametrize("kind", KINDS)
def test_matches_brute_force(kind: str) -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        shape = (int(rng.integers(0, 7)), int(rng.integers(0, 7)))
        gain = random_gain(rng, shape, kind)
        check(gain, best_total_brute_force(gain))


@pytest.mark.parametrize("kind", KINDS)
def test_matches_scipy(kind: str) -> None:
    rng = np.random.default_rng(1)
    for _ in range(25):
        shape = (int(rng.integers(1, 61)), int(rng.integers(1, 61)))
        gain = random_gain(rng, shape, kind)
        clipped = np.maximum(gain, 0)
        rows, columns = linear_sum_assignment(clipped, maximize=True)
        check(gain, float(clipped[rows, columns].sum()))


def test_unique_optimum_gives_exact_pairs() -> None:
    # Taking the largest entry first (0.9) would total 1.0 instead of 1.6.
    gain = np.array([[0.9, 0.8], [0.8, 0.1]])
    np.testing.assert_array_equal(best_matching(gain), [[0, 1], [1, 0]])


def test_may_leave_a_row_unmatched_to_gain_more() -> None:
    gain = np.array([[5.0, 1.0], [1.0, -10.0]])
    np.testing.assert_array_equal(best_matching(gain), [[0, 0]])
    assert best_total_brute_force(gain) == 5


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0)])
def test_empty(shape: tuple[int, int]) -> None:
    gain = np.zeros(shape)
    assert best_matching(gain).shape == (0, 2)
    assert best_total_brute_force(gain) == 0


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_no_positive_gain(value: float) -> None:
    assert best_matching(np.full((3, 5), value)).shape == (0, 2)


@pytest.mark.parametrize("shape", [(8, 2), (2, 8)])
def test_brute_force_size_limit(shape: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="7"):
        best_total_brute_force(np.ones(shape))


def test_total_gain() -> None:
    gain = np.arange(6.0).reshape(2, 3)
    assert total_gain(gain, np.array([[0, 2], [1, 0]])) == 5
