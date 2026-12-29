"""Random comparison of the Rust core with the reference versions.

The core routines are only reachable from Python in a build with the ``testing``
feature, which released wheels never have.
"""

from typing import Any, Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from reference.assignment import best_matching, best_total_brute_force
from reference.geometry import iou_matrix
from reference.kalman import initial_state, predict, update
from tracky import _core

BUILD_COMMAND = "maturin develop --features testing"
GATINGS = ["auto", "all_pairs", "sorted"]

# The core computes IoU in float32, the reference in float64. A buffer also rounds
# the enlarged edges to float32 (steps of 1.2e-4 px near 2000 px). The largest
# difference on this file's data is 5e-6.
IOU_TOL = 2e-5

Array = NDArray[Any]


class CoreTesting(Protocol):
    """The ``testing`` functions of ``tracky._core``.

    Declared here and not in ``_core.pyi``, so that users are not offered them.
    """

    def _testing_overlap(
        self, tracks: Array, dets: Array, min_iou: float, buffer: float, gating: str
    ) -> tuple[Array, Array, Array]: ...

    def _testing_assign(self, row_start: Array, col: Array, gain: Array, cols: int) -> Array: ...

    def _testing_filter(  # noqa: PLR0917 (mirrors the Rust signature)
        self,
        initial: Array,
        noise: Array,
        dt: Array,
        measured: Array,
        matched: Array,
        r_scale: Array,
    ) -> Array: ...


core = cast(CoreTesting, _core)


@pytest.fixture(autouse=True)
def _needs_testing_build() -> None:
    if not hasattr(_core, "_testing_overlap"):
        pytest.fail(
            f"tracky._core was built without the `testing` feature. Run: {BUILD_COMMAND}",
            pytrace=False,
        )


# Overlap


def random_boxes(rng: np.random.Generator, n: int, spread: float) -> Array:
    """``[n, 4]`` float32 boxes around a few clusters, with some very wide ones."""
    centres = rng.uniform(-100, spread, (max(1, n // 4), 2))
    centre = centres[rng.integers(0, len(centres), n)] + rng.normal(0, 25, (n, 2))
    size = rng.uniform(10, 120, (n, 2))
    size[rng.random(n) < 0.05, 0] *= 12
    return np.hstack([centre - size / 2, centre + size / 2]).astype(np.float32)


def overlap(
    tracks: Array, dets: Array, min_iou: float, buffer: float, gating: str
) -> dict[tuple[int, int], float]:
    row_start, col, gain = core._testing_overlap(tracks, dets, min_iou, buffer, gating)
    assert len(row_start) == len(tracks) + 1
    assert row_start[0] == 0
    assert row_start[-1] == len(col) == len(gain)
    pairs = {}
    for i in range(len(tracks)):
        row = col[row_start[i] : row_start[i + 1]].tolist()
        assert row == sorted(set(row))
        for k in range(row_start[i], row_start[i + 1]):
            pairs[i, int(col[k])] = float(gain[k])
    return pairs


# (tracks, detections, spread). The last sizes are above where Auto starts to sort.
@pytest.mark.parametrize(
    "shape",
    [(0, 0, 1), (0, 5, 100), (5, 0, 100), (1, 1, 1), (9, 17, 200), (40, 33, 600), (80, 70, 1900)],
    ids=str,
)
@pytest.mark.parametrize("buffer", [0.0, 0.1, 0.5])
def test_overlap(shape: tuple[int, int, int], buffer: float) -> None:
    n, m, spread = shape
    rng = np.random.default_rng([n, m, int(buffer * 10)])
    tracks = random_boxes(rng, n, spread)
    dets = random_boxes(rng, m, spread)
    k = min(n, m) // 2
    dets[:k] = tracks[:k] + rng.normal(0, 2, (k, 1)).astype(np.float32)
    exact = iou_matrix(tracks.reshape(-1, 4), dets.reshape(-1, 4), buffer)

    for min_iou in [0.0, 0.2, 0.5, 0.9]:
        results = [overlap(tracks, dets, min_iou, buffer, g) for g in GATINGS]
        # The methods share one kernel, so they agree to the bit.
        assert results[0] == results[1] == results[2]
        found = results[0]

        # Only pairs this close to the threshold may go either way. At 0, boxes
        # that are apart are not in doubt: random edges never nearly touch.
        doubtful = np.abs(exact - np.float32(min_iou)) <= IOU_TOL
        if min_iou == 0:
            doubtful &= exact > 0
        assert doubtful.sum() <= 2, "too many pairs excused to prove anything"
        must = set(zip(*np.nonzero((exact > min_iou) & ~doubtful), strict=True))
        may = must | set(zip(*np.nonzero(doubtful), strict=True))
        assert must <= found.keys() <= may
        for pair, value in found.items():
            assert value == pytest.approx(exact[pair], abs=IOU_TOL, rel=0)


@pytest.mark.parametrize("gating", GATINGS)
def test_overlap_threshold_is_exclusive(gating: str) -> None:
    # IoU exactly 0.5 and exactly 0 (touching) in float32 and float64 alike.
    track = np.array([[0, 0, 10, 10]], np.float32)
    dets = np.array([[0, 0, 10, 5], [10, 0, 20, 10]], np.float32)
    assert overlap(track, dets, 0.5, 0.0, gating) == {}
    assert overlap(track, dets, 0.0, 0.0, gating) == {(0, 0): 0.5}


@pytest.mark.parametrize("gating", GATINGS)
def test_overlap_finds_slivers(gating: str) -> None:
    # Overlaps of a quarter pixel on the left and right edges of the track.
    track = np.array([[100, 0, 120, 10]], np.float32)
    dets = np.array([[80, 0, 100.25, 10], [119.75, 0, 140, 10]], np.float32)
    assert overlap(track, dets, 0.0, 0.0, gating).keys() == {(0, 0), (0, 1)}


def test_overlap_rejects_bad_shapes() -> None:
    good = np.zeros((0, 4), np.float32)
    with pytest.raises(ValueError, match="shape"):
        core._testing_overlap(np.zeros((2, 5), np.float32), good, 0.1, 0.0, "auto")
    with pytest.raises(ValueError, match="positive size"):
        core._testing_overlap(good, np.zeros((1, 4), np.float32), 0.1, 0.0, "auto")


# Assignment


def solve(gain: Array, listed: Array) -> Array:
    """Run the core on the ``listed`` pairs of a ``[N, M]`` table and check validity."""
    rows, cols = np.nonzero(listed)
    row_start = np.concatenate([[0], np.cumsum(listed.sum(axis=1))]).astype(np.uint32)
    values = gain[rows, cols].astype(np.float32)
    pairs = core._testing_assign(row_start, cols.astype(np.uint32), values, gain.shape[1])

    assert pairs.shape == (len(pairs), 2)
    i, j = pairs[:, 0].astype(int), pairs[:, 1].astype(int)
    assert i.tolist() == sorted(set(i.tolist()))
    assert len(set(j.tolist())) == len(j)
    assert listed[i, j].all()
    assert (gain[i, j] > 0).all()
    return np.asarray(gain[i, j])


def random_table(rng: np.random.Generator, n: int, m: int, kind: str) -> tuple[Array, Array]:
    """Float32 gains as float64, and which pairs are listed."""
    density = 1.0
    if kind == "tied":
        gain = rng.integers(-2, 4, (n, m)).astype(np.float64)
        density = 0.7
    elif kind == "equal":
        gain = np.full((n, m), 0.5)
        density = 0.6
    elif kind == "mixed":
        gain = rng.uniform(-1, 1, (n, m))
    else:
        gain = rng.random((n, m))
        density = 0.1
    listed = rng.random((n, m)) < density
    return gain.astype(np.float32).astype(np.float64), listed


KINDS = ["tied", "equal", "mixed", "sparse"]


@pytest.mark.parametrize("kind", KINDS)
def test_assignment_small(kind: str) -> None:
    rng = np.random.default_rng(KINDS.index(kind))
    for _ in range(200):
        n, m = (int(v) for v in rng.integers(0, 7, 2))
        gain, listed = random_table(rng, n, m, kind)
        best = best_total_brute_force(np.where(listed, gain, 0.0))
        assert solve(gain, listed).sum() == pytest.approx(best, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_assignment_medium(kind: str) -> None:
    rng = np.random.default_rng(10 + KINDS.index(kind))
    for _ in range(15):
        n, m = (int(v) for v in rng.integers(1, 41, 2))
        gain, listed = random_table(rng, n, m, kind)
        table = np.where(listed, gain, 0.0)
        best = sum(table[i, j] for i, j in best_matching(table))
        assert solve(gain, listed).sum() == pytest.approx(best, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_assignment_large(kind: str) -> None:
    rng = np.random.default_rng(20 + KINDS.index(kind))
    for n, m in [(300, 300), (500, 120), (90, 400)]:
        gain, listed = random_table(rng, n, m, kind)
        table = np.maximum(np.where(listed, gain, 0.0), 0.0)
        best = table[linear_sum_assignment(table, maximize=True)].sum()
        assert solve(gain, listed).sum() == pytest.approx(best, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0), (3, 3)], ids=str)
def test_assignment_without_pairs(shape: tuple[int, int]) -> None:
    assert len(solve(np.zeros(shape), np.zeros(shape, bool))) == 0


def test_assignment_rejects_bad_arrays() -> None:
    def u32(*values: int) -> Array:
        return np.array(values, np.uint32)

    one = np.ones(1, np.float32)
    with pytest.raises(ValueError, match="row_start"):
        core._testing_assign(u32(0, 2), u32(0), one, 1)
    with pytest.raises(ValueError, match="columns"):
        core._testing_assign(u32(0, 1), u32(1), one, 1)
    with pytest.raises(ValueError, match="length"):
        core._testing_assign(u32(0, 1), u32(0), np.ones(2, np.float32), 1)


# Filter

# q_pos, q_vel, r, var_pos, var_vel, each relative to the box size squared.
NOISE = np.array([0.0025, 0.05, 0.0025, 0.01, 1.0], np.float32)


def corners(centre_size: Array) -> Array:
    centre, size = centre_size[..., :2], centre_size[..., 2:]
    return np.concatenate([centre - size / 2, centre + size / 2], -1).astype(np.float32)


def centre_size(box: Array) -> Array:
    x1, y1, x2, y2 = box.astype(np.float64)
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])


def reference_filter(
    initial: Array, dt: Array, measured: Array, matched: Array, r_scale: Array
) -> Array:
    """What ``_testing_filter`` should return, from the full 8x8 filter."""
    q_pos, q_vel, r, var_pos, var_vel = NOISE.astype(np.float64)
    out = np.zeros((len(dt) + 1, len(initial), 4, 5))
    for i, box in enumerate(initial):
        z = centre_size(box)
        s2 = np.tile(z[2:], 2) ** 2
        x, p = initial_state(z, var_pos * s2, var_vel * s2)
        for s in range(len(dt) + 1):
            if s > 0:
                # Noise scales with the size before each call.
                s2 = np.tile(x[2:4], 2) ** 2
                x, p = predict(x, p, float(dt[s - 1]), q_pos * s2, q_vel * s2)
                if matched[s - 1, i]:
                    s2 = np.tile(x[2:4], 2) ** 2
                    scale = float(r_scale[s - 1, i])
                    x, p = update(x, p, centre_size(measured[s - 1, i]), r * scale * s2)
            d = np.diag(p)
            out[s, i] = np.stack([x[:4], x[4:], d[:4], np.diag(p, 4), d[4:]], axis=1)
    return out


@pytest.mark.parametrize("seed", range(3))
def test_filter(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, steps = 6, 60
    start = np.hstack([rng.uniform(0, 1900, (n, 2)), rng.uniform(30, 180, (n, 2))])
    velocity = np.hstack([rng.uniform(-80, 80, (n, 2)), rng.uniform(-3, 3, (n, 2))])
    # Mostly video rates, with repeats of one time and long gaps.
    dt = rng.uniform(0.01, 0.1, steps)
    dt[rng.random(steps) < 0.1] = 0.0
    dt[rng.random(steps) < 0.05] = 1.5
    dt = dt.astype(np.float32)
    truth = start + np.cumsum(dt, dtype=np.float64)[:, None, None] * velocity
    truth[..., 2:] = np.clip(truth[..., 2:], 20, 300)
    measured = corners(truth + rng.normal(0, 1.5, truth.shape))
    matched = (rng.random((steps, n)) < 0.7).astype(np.uint8)
    matched[20:30, 0] = 0
    r_scale = (10.0 ** rng.uniform(-1, 1, (steps, n))).astype(np.float32)
    initial = corners(start)

    got = core._testing_filter(initial, NOISE, dt, measured, matched, r_scale)
    want = reference_filter(initial, dt, measured, matched, r_scale)

    assert got.shape == want.shape
    error = np.abs(got - want)
    # Position in pixels and velocity in pixels per second.
    assert error[..., 0].max() < 2e-3
    assert error[..., 1].max() < 5e-3
    # Covariances: relative to the two standard deviations each term belongs to.
    pos_sd, vel_sd = np.sqrt(want[..., 2]), np.sqrt(want[..., 4])
    for term, scale in [(2, pos_sd**2), (3, pos_sd * vel_sd), (4, vel_sd**2)]:
        assert (error[..., term] / scale).max() < 2e-5


def test_filter_rejects_bad_shapes() -> None:
    box = np.array([[0, 0, 10, 10]], np.float32)
    with pytest.raises(ValueError, match="measured"):
        core._testing_filter(
            box,
            NOISE,
            np.zeros(2, np.float32),
            np.zeros((1, 1, 4), np.float32),
            np.zeros((2, 1), np.uint8),
            np.ones((2, 1), np.float32),
        )
