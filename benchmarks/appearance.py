"""ID switches with and without appearance, and the time of one update with it.

    python -m benchmarks.appearance

Plays made-up crowds in which people cross each other, hide behind the person in front and
now and then go unseen, and counts how often an object's track id changes. The object behind
every detection is known. Each object has a look: a random unit vector of 128 numbers. A
detection's embedding is its object's look plus noise, at one of three noise levels (the
length of the noise, against a look of length 1). The noise is drawn fresh for every
detection, so the embeddings of one object vary from frame to frame.

ID switches are counted for ``botsort`` and ``deepocsort``, each with and without appearance.
``ocsort`` is ``deepocsort`` without appearance, so it is the baseline of ``deepocsort``.

The second table is the time of one ``update`` with 100 and with 500 boxes and 512 numbers per
embedding, for ``botsort(appearance=True)`` and ``deepocsort``. The embeddings are made before
the time is taken. Each time is the median of 20 updates, after a warm-up.

These crowds are not real video. They show how appearance behaves on crowds like these, as
noted in ``docs/decisions/0005-appearance.md``.

What these crowds cannot show:

- Every detection has a score of 0.9, so the strong and weak levels never differ, and the
  score weight of ``AppearanceMemory(by_score=True)`` has nothing to act on.
- A hidden spell does not spoil an embedding: the look is the same before and after. So the
  crowds say nothing about a look that changes while an object is hidden.
- Most id switches that remain come from tracks removed after 1 second (``max_unseen_s``),
  not from a wrong choice between overlapping boxes. Appearance cannot help there.
- The looks are random unit vectors, not the output of a re-identification network.

No value is tuned here. The presets are run as they are.
"""

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

import tracky
from tracky import Config, Tracker
from tracky.config import uses_appearance

SIDE = 600.0  # side of the square frame, in pixels, so that people cross often
OBJECTS = 40
FRAMES = 300  # 10 seconds
FPS = 30.0
MISS = 0.02  # chance that a visible object goes unseen in a frame
HIDE = (1, 15)  # frames an unseen object stays unseen
DIM = 128
NOISES = (0.3, 0.7, 1.5)  # length of the embedding noise, against a look of length 1
SEEDS = tuple(range(4))
TIME_DIM = 512
TIME_BOXES = (100, 500)
TIME_REPEATS = 20


class Frame(NamedTuple):
    """The detections of one frame and the object behind each row."""

    dets: NDArray[np.float32]
    """Rows ``[x1, y1, x2, y2, score, class]``."""
    embeddings: NDArray[np.float32]
    """One row of ``DIM`` numbers per detection."""
    owners: NDArray[np.int64]
    """The object of each row."""


@dataclass(frozen=True, slots=True)
class Job:
    """One crowd: its random seed and the noise of its embeddings."""

    seed: int
    noise: float


def unit_rows(rng: np.random.Generator, count: int, dim: int) -> NDArray[np.float64]:
    """Random unit vectors, one per row."""
    rows = rng.normal(size=(count, dim))
    return np.asarray(rows / np.linalg.norm(rows, axis=1, keepdims=True), dtype=np.float64)


def make_crowd(job: Job) -> list[Frame]:
    """Play the crowd of ``job``: people cross, hide behind others and go unseen."""
    rng = np.random.default_rng(job.seed)
    pos = rng.uniform(0, SIDE, (OBJECTS, 2))
    height = rng.uniform(60, 120, OBJECTS)
    size = np.column_stack([0.4 * height, height])
    vel = unit_rows(rng, OBJECTS, 2) * (height * rng.uniform(0.2, 1.0, OBJECTS))[:, None]
    looks = unit_rows(rng, OBJECTS, DIM)
    hidden = np.zeros(OBJECTS, dtype=np.int64)
    frames: list[Frame] = []
    for _ in range(FRAMES):
        pos += vel / FPS
        bounce = ((pos < 0) & (vel < 0)) | ((pos > SIDE) & (vel > 0))
        vel = np.where(bounce, -vel, vel)
        missed = rng.random(OBJECTS) < MISS
        hidden = np.where(hidden > 0, hidden - 1, np.where(missed, rng.integers(*HIDE, OBJECTS), 0))
        # A person is hidden when another one, closer and in front, covers most of them.
        apart = pos[:, None, :] - pos[None, :, :]
        close = np.hypot(apart[..., 0], apart[..., 1]) < 0.6 * height[None, :]
        behind = (close & (pos[:, None, 1] > pos[None, :, 1])).any(axis=0)
        seen = np.flatnonzero((hidden == 0) & ~behind)
        count = len(seen)
        centre = pos[seen] + rng.normal(0, 0.03, (count, 2)) * size[seen]
        box = size[seen] * np.exp(rng.normal(0, 0.03, (count, 2)))
        rows = np.column_stack(
            [centre - box / 2, centre + box / 2, np.full(count, 0.9), np.zeros(count)]
        )
        noise = rng.normal(0, job.noise / np.sqrt(DIM), (count, DIM))
        embeddings = looks[seen] + noise
        frames.append(Frame(rows.astype(np.float32), embeddings.astype(np.float32), seen))
    return frames


def variants() -> dict[str, Config]:
    """The two presets, each with and without appearance."""
    return {
        "botsort": tracky.presets.botsort(),
        "botsort + appearance": tracky.presets.botsort(appearance=True),
        "ocsort (deepocsort without)": tracky.presets.ocsort(),
        "deepocsort": tracky.presets.deepocsort(),
    }


def count_switches(
    frames: Iterable[Frame],
    step: Callable[[Frame], tuple[list[int], list[int]]],
) -> int:
    """Count the times an object's track id changes.

    ``step`` returns the track id and the input row of each track matched in a frame. An
    object seen for the first time is not a switch.
    """
    last: dict[int, int] = {}
    switches = 0
    for frame in frames:
        ids, rows = step(frame)
        for track, row in zip(ids, rows, strict=True):
            if row < 0:
                continue
            owner = int(frame.owners[row])
            if owner in last and last[owner] != track:
                switches += 1
            last[owner] = track
    return switches


def switches_of(config: Config, frames: list[Frame]) -> int:
    """ID switches of a new tracker with ``config`` on ``frames``."""
    tracker = Tracker(config, fps=FPS)
    appearing = uses_appearance(config)

    def step(frame: Frame) -> tuple[list[int], list[int]]:
        tracks = tracker.update(
            frame.dets.copy(), embeddings=frame.embeddings if appearing else None
        )
        ids: list[int] = tracks.ids.tolist()
        rows: list[int] = tracks.det_index.tolist()
        return ids, rows

    return count_switches(frames, step)


def run(job: Job) -> tuple[Job, dict[str, int]]:
    """The ID switches of every variant on the crowd of ``job``."""
    frames = make_crowd(job)
    return job, {name: switches_of(config, frames) for name, config in variants().items()}


def time_update(config: Config, boxes: int) -> float:
    """Median milliseconds of one update with ``boxes`` boxes and ``TIME_DIM`` numbers each."""
    rng = np.random.default_rng(boxes)
    columns = int(np.ceil(np.sqrt(boxes)))
    # A grid of boxes that each overlap only themselves, jittered a little every frame.
    grid = np.array([(i % columns, i // columns) for i in range(boxes)], dtype=np.float32)
    looks = unit_rows(rng, boxes, TIME_DIM).astype(np.float32)
    tracker = Tracker(config, fps=FPS)
    appearing = uses_appearance(config)

    def frame() -> NDArray[np.float32]:
        jitter = rng.normal(0, 1, (boxes, 2)).astype(np.float32)
        corner = grid * 60.0 + jitter
        dets = np.zeros((boxes, 6), dtype=np.float32)
        dets[:, :2] = corner
        dets[:, 2:4] = corner + 50.0
        dets[:, 4] = 0.9
        return dets

    frames = [frame() for _ in range(5 + TIME_REPEATS)]
    embeddings = [looks] * len(frames) if appearing else [None] * len(frames)
    for dets, embedding in zip(frames[:5], embeddings[:5], strict=True):
        tracker.update(dets, embeddings=embedding)
    times = []
    for dets, embedding in zip(frames[5:], embeddings[5:], strict=True):
        start = time.perf_counter()
        tracker.update(dets, embeddings=embedding)
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1e3


def render_switches(totals: dict[str, dict[float, int]]) -> str:
    """A table with one row per variant and one column per noise level."""
    lines = [
        f"{'ID switches':<30}"
        + "".join(f"{f'noise {noise:g}':>12}" for noise in NOISES)
        + f"{'total':>10}"
    ]
    for name, row in totals.items():
        values = [row[noise] for noise in NOISES]
        lines.append(f"{name:<30}" + "".join(f"{v:>12}" for v in values) + f"{sum(values):>10}")
    return "\n".join(lines)


def main() -> None:
    """Run every crowd, print the table of ID switches and then the timings."""
    totals: dict[str, dict[float, int]] = {}
    for noise in NOISES:
        for seed in SEEDS:
            _, counts = run(Job(seed, noise))
            for name, count in counts.items():
                row = totals.setdefault(name, {})
                row[noise] = row.get(noise, 0) + count
    print(
        f"ID switches over {len(SEEDS)} crowds of {OBJECTS} people for {FRAMES} frames, "
        f"{DIM} numbers per embedding."
    )
    print(render_switches(totals))
    print()
    print(f"Time of one update with {TIME_DIM} numbers per embedding, median of {TIME_REPEATS}:")
    print(f"{'preset':<30}" + "".join(f"{f'{n} boxes':>14}" for n in TIME_BOXES))
    for name, config in {
        "botsort + appearance": tracky.presets.botsort(appearance=True),
        "deepocsort": tracky.presets.deepocsort(),
    }.items():
        times = [time_update(config, boxes) for boxes in TIME_BOXES]
        print(f"{name:<30}" + "".join(f"{t:>12.3f} ms" for t in times))


if __name__ == "__main__":
    main()
