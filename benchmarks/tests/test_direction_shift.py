"""Tests for the ID switch count of the direction benchmark."""

from collections.abc import Callable, Iterator

import numpy as np
import pytest
from numpy.typing import NDArray

from benchmarks.direction_shift import Frame, count_switches

Step = Callable[[NDArray[np.float32]], tuple[list[int], list[int]]]


def frame(*owners: int) -> Frame:
    return Frame(np.zeros((len(owners), 6), np.float32), np.array(owners, np.int64))


def scripted(*answers: tuple[list[int], list[int]]) -> Step:
    """A step that gives these answers, one per frame."""
    replies: Iterator[tuple[list[int], list[int]]] = iter(answers)

    def step(dets: NDArray[np.float32]) -> tuple[list[int], list[int]]:
        return next(replies)

    return step


Answers = list[tuple[list[int], list[int]]]


@pytest.mark.parametrize(
    ("owners", "answers", "switches"),
    [
        # Object 5 moves from track 1 to track 2, and object 6 from track 2 to 1.
        ([(5, 6), (5, 6)], [([1, 2], [0, 1]), ([2, 1], [0, 1])], 2),
        # Object 5 is first seen on track 2, which is not a switch. Row -1 is unmatched.
        ([(5,), (5,)], [([1], [-1]), ([2], [0])], 0),
        # Object 5 is on track 1, unseen for a frame, then on track 2: one switch.
        ([(5,), (), (5,)], [([1], [0]), ([], []), ([2], [0])], 1),
    ],
)
def test_counts_objects_that_change_track(
    owners: list[tuple[int, ...]], answers: Answers, switches: int
) -> None:
    frames = [frame(*row) for row in owners]
    assert count_switches(frames, scripted(*answers)) == switches
