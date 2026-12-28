"""One-to-one matching that maximises total gain.

Several matchings can have the same total. Tests of other implementations must compare
totals and validity, not the exact pairs, unless the optimum is known to be unique.

Precondition for every function here: ``gain`` is a finite ``[N, M]`` array.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_BRUTE_FORCE_LIMIT = 7


def _min_cost_assignment(cost: FloatArray) -> list[int]:
    """Hungarian method on a square ``[n, n]`` cost matrix, in O(n^3).

    Returns the row assigned to each column. Every row and column has a price
    (``row_price``, ``col_price``) such that the reduced cost
    ``cost - row_price - col_price`` is never negative, and is zero on assigned pairs.
    Rows are added one at a time. Each addition finds the cheapest path of reassignments
    that ends at a free column, as in Dijkstra's shortest path search.
    """
    n = len(cost)
    row_price = np.zeros(n)
    col_price = np.zeros(n)
    row_of_col = [-1] * n

    for new_row in range(n):
        distance = np.full(n, np.inf)  # cheapest known path to each column
        previous = [-1] * n  # column before this one on that path, -1 for the start
        done = [False] * n
        row, column, travelled = new_row, -1, 0.0
        while True:
            for j in range(n):
                if not done[j]:
                    through = travelled + cost[row, j] - row_price[row] - col_price[j]
                    if through < distance[j]:
                        distance[j] = through
                        previous[j] = column
            column = min((j for j in range(n) if not done[j]), key=lambda j: float(distance[j]))
            travelled = float(distance[column])
            done[column] = True
            if row_of_col[column] == -1:
                break
            row = row_of_col[column]

        # Shift prices so reduced costs stay non-negative and are zero along the path.
        row_price[new_row] += travelled
        for j in range(n):
            if done[j] and j != column:
                row_price[row_of_col[j]] += travelled - distance[j]
                col_price[j] -= travelled - distance[j]

        # Flip the path: each column on it takes the row of the column before it.
        while column != -1:
            before = previous[column]
            row_of_col[column] = new_row if before == -1 else row_of_col[before]
            column = before

    return row_of_col


def best_matching(gain: FloatArray) -> IntArray:
    """Pairs ``[K, 2]`` of ``(row, column)``, sorted by row, with the largest total gain.

    Only pairs with ``gain > 0`` are used. Rows and columns may stay unmatched.
    """
    gain = np.asarray(gain, dtype=np.float64)
    rows, columns = gain.shape
    n = max(rows, columns)
    # Being unmatched costs 0. So do non-positive pairs and padding, which are dropped.
    cost = np.zeros((n, n))
    cost[:rows, :columns] = -np.maximum(gain, 0.0)
    pairs = sorted(
        (i, j)
        for j, i in enumerate(_min_cost_assignment(cost))
        if i < rows and j < columns and gain[i, j] > 0
    )
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def best_total_brute_force(gain: FloatArray) -> float:
    """Largest total gain of ``gain [N, M]``, found by trying every matching.

    Raises ValueError above 7 rows or columns.
    """
    gain = np.asarray(gain, dtype=np.float64)
    rows, columns = gain.shape
    if rows > _BRUTE_FORCE_LIMIT or columns > _BRUTE_FORCE_LIMIT:
        raise ValueError(f"brute force is limited to 7 rows and columns, got {gain.shape}")

    def best_from(row: int, used: frozenset[int]) -> float:
        if row == rows:
            return 0.0
        best = best_from(row + 1, used)  # leave this row unmatched
        for j in range(columns):
            if j not in used and gain[row, j] > 0:
                best = max(best, float(gain[row, j]) + best_from(row + 1, used | {j}))
        return best

    return best_from(0, frozenset())


def total_gain(gain: FloatArray, pairs: IntArray) -> float:
    """Sum of ``gain [N, M]`` over ``pairs [K, 2]``."""
    return float(np.asarray(gain, dtype=np.float64)[pairs[:, 0], pairs[:, 1]].sum())
