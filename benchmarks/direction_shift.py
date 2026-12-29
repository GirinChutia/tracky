"""ID switches of ``ocsort`` with and without a minimum shift for its direction.

    python -m benchmarks.direction_shift

Plays made-up crowds in which the object behind every detection is known, and counts
how often an object's track id changes. Objects move in straight lines, bounce off the
edges of a square frame and go unseen in 1% of frames. The detector's error is a
fraction of the box size. A speed is the typical speed in box heights per second; each
object gets a random factor from 0.3 to 1.5 of it.

This is not real video. It shows how the minimum shift behaves on crowds like these, as
noted in ``docs/decisions/0003-motion-trackers.md``.
"""

import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

import tracky
from tracky import Config, Tracker

SPEEDS = (0.0, 0.3, 1.0, 3.0)  # box heights per second
JITTERS = (0.01, 0.03, 0.05)  # detector error, as a fraction of the box size
SHIFTS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)  # Direction.min_shift to try
SEEDS = tuple(range(8))
OBJECTS = 60
FRAMES = 300  # 10 seconds
FPS = 30.0
MISS = 0.01  # chance that a visible object is unseen in a frame
WIDTH = 1200.0  # side of the square frame, in pixels
MAX_WORKERS = 8


@dataclass(frozen=True, slots=True)
class Job:
    """One crowd: its random seed, speed and jitter."""

    seed: int
    speed: float
    jitter: float


class Frame(NamedTuple):
    """The detections of one frame, and the object behind each row."""

    dets: NDArray[np.float32]
    """Rows ``[x1, y1, x2, y2, score, class]``, as the tracker takes them."""
    owners: NDArray[np.int64]
    """The object of each row of ``dets``."""


def make_frames(job: Job) -> list[Frame]:
    """Play the crowd of ``job`` and return what a detector would see in each frame."""
    rng = np.random.default_rng(job.seed)
    pos = rng.uniform(0, WIDTH, (OBJECTS, 2))
    height = rng.uniform(80, 160, OBJECTS)
    size = np.column_stack([0.4 * height, height])
    angle = rng.uniform(0, 2 * np.pi, OBJECTS)
    # Mostly sideways, as people on a street are.
    heading = np.column_stack([np.cos(angle), 0.3 * np.sin(angle)])
    speed = job.speed * height * rng.uniform(0.3, 1.5, OBJECTS)  # pixels per second
    vel = heading * speed[:, None]
    hidden = np.zeros(OBJECTS, dtype=np.int64)  # frames left unseen
    frames: list[Frame] = []
    for _ in range(FRAMES):
        pos += vel / FPS
        bounce = ((pos < 0) & (vel < 0)) | ((pos > WIDTH) & (vel > 0))
        vel = np.where(bounce, -vel, vel)
        missed = rng.random(OBJECTS) < MISS
        hidden = np.where(hidden > 0, hidden - 1, np.where(missed, rng.integers(1, 12, OBJECTS), 0))
        seen = np.flatnonzero(hidden == 0)
        count = len(seen)
        centre = pos[seen] + rng.normal(0, job.jitter, (count, 2)) * size[seen]
        box_size = size[seen] * np.exp(rng.normal(0, job.jitter, (count, 2)))
        rows = np.column_stack(
            [centre - box_size / 2, centre + box_size / 2, np.full(count, 0.9), np.zeros(count)]
        )
        frames.append(Frame(rows.astype(np.float32), seen))
    return frames


def variants() -> dict[str, Config]:
    """The ``ocsort`` preset without a direction, and with each minimum shift in ``SHIFTS``."""
    base = tracky.presets.ocsort()
    first, second = base.stages
    found = {"no direction": replace(base, stages=[replace(first, prefer=()), second])}
    for shift in SHIFTS:
        preference = first.prefer[0]
        assert isinstance(preference, tracky.Direction)
        direction = replace(preference, min_shift=shift)
        found[f"min_shift {shift:g}"] = replace(
            base, stages=[replace(first, prefer=[direction]), second]
        )
    return found


def count_switches(
    frames: Iterable[Frame],
    step: Callable[[NDArray[np.float32]], tuple[list[int], list[int]]],
) -> int:
    """Count the times an object's track id changes.

    ``step`` takes the detections of a frame and returns the track id and the input row
    of each matched track. An object seen for the first time is not a switch.
    """
    last: dict[int, int] = {}
    switches = 0
    for frame in frames:
        ids, rows = step(frame.dets)
        for track, row in zip(ids, rows, strict=True):
            if row < 0:
                continue
            owner = int(frame.owners[row])
            if owner in last and last[owner] != track:
                switches += 1
            last[owner] = track
    return switches


def switches_of(config: Config, frames: Sequence[Frame]) -> int:
    """ID switches of a new tracker with ``config`` on ``frames``."""
    tracker = Tracker(config, fps=FPS)

    def step(dets: NDArray[np.float32]) -> tuple[list[int], list[int]]:
        tracks = tracker.update(dets.copy())
        ids: list[int] = tracks.ids.tolist()
        rows: list[int] = tracks.det_index.tolist()
        return ids, rows

    return count_switches(frames, step)


def run(job: Job) -> tuple[Job, dict[str, int]]:
    """The switches of every variant on the crowd of ``job``."""
    frames = make_frames(job)
    return job, {name: switches_of(config, frames) for name, config in variants().items()}


def render(totals: dict[str, dict[tuple[float, float], int]]) -> str:
    """A table with one row per variant and one column per speed and jitter."""
    cells = [(speed, jitter) for speed in SPEEDS for jitter in JITTERS]
    lines = [
        f"{'ID switches':<20}"
        + "".join(f"{f'{speed:g}/{jitter:.0%}':>8}" for speed, jitter in cells)
        + f"{'total':>8}"
    ]
    for name, row in totals.items():
        values = [row[cell] for cell in cells]
        lines.append(f"{name:<20}" + "".join(f"{v:>8}" for v in values) + f"{sum(values):>8}")
    return "\n".join(lines)


def main() -> None:
    """Run every crowd and print the table."""
    jobs = [Job(seed, speed, jitter) for speed in SPEEDS for jitter in JITTERS for seed in SEEDS]
    totals: dict[str, dict[tuple[float, float], int]] = {}
    workers = min(MAX_WORKERS, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, counts in pool.map(run, jobs):
            for name, count in counts.items():
                row = totals.setdefault(name, {})
                row[(job.speed, job.jitter)] = row.get((job.speed, job.jitter), 0) + count
    print(
        f"Columns: speed in box heights per second / jitter as a share of the box size. "
        f"Each cell sums {len(SEEDS)} crowds of {OBJECTS} objects over {FRAMES} frames."
    )
    print(render(totals))


if __name__ == "__main__":
    main()
