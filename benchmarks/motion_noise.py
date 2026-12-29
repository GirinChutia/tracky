"""How the default motion noise was chosen. See ``docs/motion-noise.md``.

    python -m benchmarks.motion_noise FOLDER

``FOLDER`` holds MEVA's ``annotation/DIVA-phase-2/MEVA/kitware`` files. The filter
here is a plain NumPy version of the one in the Rust core, run on many boxes at once.
"""

import argparse
import itertools
import re
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Setting = tuple[float, float, float]  # position, velocity and start velocity noise

RATE = 30  # frames per second of the videos
WINDOW = 4 * RATE  # frames
HIDDEN = (2.0, 2.5)  # seconds within a window
RATES = (30, 15, 10, 5)  # at which the tracker is fed
DETECTION_NOISE = 0.05
MARGIN = 0.005  # settings this close to the best count as equally good
MIN_SIZE = 0.01
DRAWS = 4  # random choices of windows and camera motion, averaged
DEFAULT: Setting = (0.35, 0.75, 1)
GRID: list[Setting] = list(
    itertools.product(
        (0, 0.05, 0.1, 0.2, 0.35, 0.5),
        (0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4),
        (0.5, 1, 2, 4),
    )
)
# Pan and tilt: standard deviation of the speed in pixels per second (32 pixels are
# one degree for 60 degrees across 1920 pixels), and how long a speed lasts in seconds.
CAMERA = ((5 * 32, 1.0), (2 * 32, 0.5))

BOX = re.compile(
    r"'g0': '(-?\d+) (-?\d+) (-?\d+) (-?\d+)'.*?'id1': (\d+), 'keyframe': True, .*?'ts0': (\d+)"
)
KIND = re.compile(r"'cset3': \{'(person|vehicle)'.*?'id1': (\d+)")


def read_windows(path: Path) -> list[Array]:
    """Up to four windows ``[WINDOW, 4]`` of centre and size for each person or vehicle.

    Only boxes marked as keyframes are used, with at most 5 frames between them.
    """
    kinds = path.with_name(path.name.replace(".geom.", ".types.")).read_text()
    wanted = {int(number) for _, number in KIND.findall(kinds)}
    tracks: dict[int, dict[int, list[int]]] = {}
    for *box, track, frame in BOX.findall(path.read_text()):
        if int(track) in wanted:
            tracks.setdefault(int(track), {}).setdefault(int(frame), [int(v) for v in box])
    rng = np.random.default_rng(0)
    found: list[Array] = []
    for boxes in tracks.values():
        keys = np.array(sorted(boxes), dtype=np.int64)
        if len(keys) < 20:
            continue
        corners = np.array([boxes[k] for k in sorted(boxes)], dtype=np.float64)
        grid = np.arange(keys[0], keys[-1] + 1)
        dense = np.stack([np.interp(grid, keys, corners[:, c]) for c in range(4)], axis=1)
        gap = np.diff(keys)[np.clip(np.searchsorted(keys, grid, "right") - 1, 0, len(keys) - 2)]
        size: Array = dense[:, 2:] - dense[:, :2]
        track_windows = [
            np.c_[(dense[a:b, :2] + dense[a:b, 2:]) / 2, size[a:b]]
            for a in range(0, len(grid) - WINDOW, WINDOW // 2)
            for b in [a + WINDOW]
            if np.min(size[a:b]) >= 20 and np.max(gap[a:b]) <= 5
        ]
        found += [track_windows[i] for i in rng.permutation(len(track_windows))[:4]]
    return found


def select(windows: Array, rng: np.random.Generator, count: int = 200) -> list[Array]:
    """Windows of moving and of fast objects (0.2 and 0.75 box sizes per second)."""
    step = (windows[:, RATE:, :2] - windows[:, :-RATE, :2]) / windows[:, :-RATE, 2:]
    speed = np.linalg.norm(step, axis=2).mean(axis=1)
    chosen = []
    for above in (0.2, 0.75):
        kept = windows[speed > above]
        chosen.append(kept[rng.permutation(len(kept))[:count]])
    return chosen


def with_camera(windows: Array, seed: int) -> Array:
    """The same objects seen by a camera that pans and tilts at random."""
    rng = np.random.default_rng(seed)
    out = windows.copy()
    for axis, (deviation, lasting) in enumerate(CAMERA):
        keep = np.exp(-1 / RATE / lasting)
        speed = rng.normal(size=len(out)) * deviation
        offset = np.zeros(len(out))
        for frame in range(1, WINDOW):
            fresh = np.sqrt(1 - keep**2) * deviation * rng.normal(size=len(out))
            speed = keep * speed + fresh
            offset = offset + speed / RATE
            out[:, frame, axis] += offset
    return out


def overlap(a: Array, b: Array) -> Array:
    """IoU of boxes ``[N, 4]`` given as centre and size, row by row."""
    low = np.maximum(a[:, :2] - a[:, 2:] / 2, b[:, :2] - b[:, 2:] / 2)
    high = np.minimum(a[:, :2] + a[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2)
    both = np.maximum(high - low, 0).prod(axis=1)
    return np.asarray(both / (a[:, 2:].prod(axis=1) + b[:, 2:].prod(axis=1) - both))


def predict_all(
    detected: Array, true: Array, dt: float, seen: NDArray[np.bool_], s: Setting
) -> Array:
    """IoU ``[N, K]`` of each frame's predicted box with the true one; column 0 is unused."""
    q_pos, q_vel, var_vel = np.square(s)
    r = DETECTION_NOISE**2

    def variance_scale(state: Array) -> Array:
        return np.asarray(np.tile(np.maximum(state[:, 2:], MIN_SIZE), 2) ** 2)

    pos = detected[:, 0].copy()
    vel, p_pv = np.zeros_like(pos), np.zeros_like(pos)
    p_pp, p_vv = r * variance_scale(pos), var_vel * variance_scale(pos)
    result = np.zeros(detected.shape[:2])
    for k in range(1, detected.shape[1]):
        scale = variance_scale(pos)
        pos = pos + dt * vel
        p_pp = p_pp + dt * (2 * p_pv + dt * p_vv) + (q_pos * dt + q_vel * dt**3 / 3) * scale
        p_pv = p_pv + dt * p_vv + q_vel * dt**2 / 2 * scale
        p_vv = p_vv + q_vel * dt * scale
        low = pos[:, 2:] < MIN_SIZE
        pos[:, 2:][low] = MIN_SIZE
        vel[:, 2:][low & (vel[:, 2:] < 0)] = 0
        result[:, k] = overlap(pos, true[:, k])
        if seen[k]:
            # The engine scales by the predicted size, not the detected one.
            noise = r * variance_scale(pos)
            total = p_pp + noise
            error = detected[:, k] - pos
            pos = pos + p_pp / total * error
            vel = vel + p_pv / total * error
            p_vv = np.maximum(p_vv - p_pv**2 / total, p_vv * noise / total)
            p_pp, p_pv = p_pp * noise / total, p_pv * noise / total
            pos[:, 2:] = np.maximum(pos[:, 2:], MIN_SIZE)
    return result


def score(setting: Setting, sets: Sequence[Array]) -> float:
    """Mean IoU, half while the object is visible and half when it reappears."""
    values = []
    for windows, rate in itertools.product(sets, RATES):
        step = RATE // rate
        true = windows[:, ::step]
        time = np.arange(true.shape[1]) / rate
        error = np.random.default_rng(1).normal(size=true.shape) * np.tile(true[:, :, 2:], 2)
        seen = (time < HIDDEN[0]) | (time >= HIDDEN[1])
        found = predict_all(true + DETECTION_NOISE * error, true, 1 / rate, seen, setting)
        back = int(np.argmax(time >= HIDDEN[1]))
        visible = seen & (time > 0)
        visible[back] = False
        values.append((found[:, visible].mean() + found[:, back].mean()) / 2)
    return float(np.mean(values))


def choose(scores: Array) -> int:
    """Of the settings within `MARGIN` of the best, the one with the most velocity noise.

    Losing a fast object costs more than a slightly rougher box.
    """
    close = np.flatnonzero(scores >= np.max(scores) - MARGIN)
    return int(max(close, key=lambda i: (GRID[i][1], scores[i])))


def main(argv: Sequence[str] | None = None) -> None:
    """Choose on every other recording day and check on the rest."""
    parser = argparse.ArgumentParser(prog="python -m benchmarks.motion_noise")
    parser.add_argument("folder", type=Path)
    files = sorted(parser.parse_args(argv).folder.rglob("*.geom.yml"), key=lambda p: p.name)
    if not files:
        raise SystemExit("no *.geom.yml files found")
    days = sorted({path.name[:10] for path in files})
    with ProcessPoolExecutor() as pool:
        by_file = list(zip(files, pool.map(read_windows, files, chunksize=4), strict=True))
        parts = [
            np.stack([w for path, found in by_file if path.name[:10] in part for w in found])
            for part in (days[::2], days[1::2])
        ]
        for title, camera in (("fixed cameras only", False), ("fixed and moving cameras", True)):
            results = np.zeros((2, len(GRID)))
            for (i, part), draw in itertools.product(enumerate(parts), range(DRAWS)):
                sets = select(part, np.random.default_rng(draw))
                if camera:
                    sets += [with_camera(w, 10 * draw + j) for j, w in enumerate(sets)]
                scores = list(pool.map(partial(score, sets=sets), GRID, chunksize=4))
                results[i] += np.array(scores) / DRAWS
            rows = (
                ("chosen by the rule", choose(results[0])),
                ("default", GRID.index(DEFAULT)),
                ("best", int(np.argmax(results[0]))),
                ("best on the other days", int(np.argmax(results[1]))),
            )
            print(f"{title}: position, velocity, start velocity; score, score on the other days")
            for label, k in rows:
                print(f"  {label:<24}{GRID[k]!s:<18}{results[0][k]:.4f}  {results[1][k]:.4f}")


if __name__ == "__main__":
    main()
