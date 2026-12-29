"""100,000 frames in one process: memory and speed must not drift.

A cycle of `CYCLE` frames, with objects born and dying and the crowd size
changing, is played again and again with time moving on. Every full cycle is the
same work, so its duration can be compared between the start and the end. The
first `WARMUP` cycles let buffers and allocator pools reach their full size.

Memory is what the process holds *now*. ``resource.getrusage`` only gives the
peak, which the warm-up may set high enough to hide any later growth.
"""

import ctypes
import gc
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from tracky import Tracker

FRAMES = 100_000
CYCLE = 2_000
WARMUP = 10  # cycles
EDGE = 5  # cycles whose fastest one stands for the start and for the end
MAX_GROWTH = 1024 * 1024  # bytes
MAX_SLOWDOWN = 1.5  # far above the noise between the fastest of EDGE cycles


def memory_reader() -> Callable[[], int] | None:
    """A function that returns the bytes this process holds now, or None."""
    if sys.platform == "linux":
        status = Path("/proc/self/status")

        def linux() -> int:
            # Swapped out pages still belong to the process.
            lines = status.read_text().splitlines()
            fields = dict(line.split(":", 1) for line in lines)
            return 1024 * sum(int(fields[name].split()[0]) for name in ("VmRSS", "VmSwap"))

        return linux
    if sys.platform == "darwin":
        library = ctypes.CDLL("/usr/lib/libproc.dylib")

        def darwin() -> int:
            # struct rusage_info_v0: a 16 byte uuid, then 64-bit counters. The
            # eighth is the physical footprint, which unlike the resident size
            # still counts pages that macOS has compressed.
            info = (ctypes.c_uint64 * 12)()
            if library.proc_pid_rusage(os.getpid(), 0, ctypes.byref(info)) != 0:
                raise OSError("proc_pid_rusage failed")
            return int(info[2 + 7])

        return darwin
    return None


def cycle_of_frames() -> list[NDArray[np.float32]]:
    """Detections of `CYCLE` frames of a crowd of 0 to about 300, and two of 1,200."""
    rng = np.random.default_rng(0)
    objects = np.empty((0, 6))  # x, y, vx, vy, size, class
    frames = []
    for index in range(CYCLE):
        wanted = 150 * (1 - np.cos(2 * np.pi * index / 500))
        born = int(rng.poisson(2 + max(0.0, wanted - len(objects)) * 0.1))
        new = np.c_[
            rng.uniform(0, 4000, (born, 2)),
            rng.normal(0, 3, (born, 2)),
            rng.uniform(20, 80, born),
            rng.integers(0, 3, born),
        ]
        survive = rng.random(len(objects)) > (0.2 if len(objects) > wanted else 0.01)
        objects = np.vstack([objects[survive], new])
        objects[:, :2] += objects[:, 2:4]
        if index % 1000 == 999:  # a frame large enough to release the interpreter lock
            corner = rng.uniform(0, 4000, (1200, 2))
            size, class_id = np.full((1200, 1), 40.0), np.zeros(1200)
        else:
            seen = np.flatnonzero(rng.random(len(objects)) < 0.9)
            size, class_id = objects[seen, 4:5], objects[seen, 5]
            corner = objects[seen, :2]
        dets = np.c_[corner, corner + size, rng.random(len(corner)), class_id]
        frames.append(dets.astype(np.float32))
    return frames


@pytest.mark.slow
def test_memory_and_speed_stay_flat() -> None:
    """See the module docstring."""
    memory = memory_reader()
    if memory is None:
        pytest.skip(f"no reliable way to read current memory with the stdlib on {sys.platform}")
    frames = cycle_of_frames()
    tracker = Tracker("bytetrack", include=("tentative", "lost"), confirm_hits=2)
    invalid = np.array([[0, 0, -1, -1, 0.9, 0]], dtype=np.float32)
    cycles = FRAMES // CYCLE
    seconds = np.zeros(cycles)  # allocated up front, like everything that is kept
    refused = 0
    before = 0
    clock = 0.0

    for cycle in range(cycles):
        if cycle == WARMUP:
            gc.collect()
            before = memory()
        start = time.perf_counter()
        for index, dets in enumerate(frames):
            clock += 1 / 30
            tracker.update(dets, clock)
            if index % 100 == 0:  # the error paths must not leak either
                for bad, timestamp in ((invalid, clock + 0.001), (dets, clock - 1)):
                    try:
                        tracker.update(bad, timestamp)
                    except ValueError:
                        refused += 1
        seconds[cycle] = time.perf_counter() - start
        if cycle % 20 == 19:
            tracker.reset()
    gc.collect()
    growth = memory() - before

    stats = tracker.stats
    first, last = seconds[WARMUP : WARMUP + EDGE].min(), seconds[-EDGE:].min()
    print(
        f"{stats.frames} frames, {stats.tracks_started} tracks, grew {growth / 1024:.0f} KiB, "
        f"per frame {first / CYCLE * 1e6:.1f} us at the start, "
        f"{last / CYCLE * 1e6:.1f} us at the end"
    )
    assert stats.frames == FRAMES
    assert refused == 2 * cycles * len(frames[::100])
    assert stats.tracks_started > FRAMES, "too few births to show anything"
    assert growth < MAX_GROWTH, f"memory grew by {growth / 1024:.0f} KiB after warm-up"
    assert last < MAX_SLOWDOWN * first, f"a cycle took {first:.3f} s, later {last:.3f} s"
