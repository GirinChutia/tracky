"""The multi-camera stream pool: FIFO order, parallelism, determinism and lifecycle."""

# The tests deliberately pass wrong types and dynamic options.
# ruff: noqa: ANN401

import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tracky import (
    Config,
    ConfigError,
    Custom,
    IoU,
    Match,
    ScoreLevels,
    StreamPool,
    Tracker,
    Tracks,
)

FIELDS = (
    "ids",
    "boxes",
    "scores",
    "class_ids",
    "det_index",
    "states",
    "age_s",
    "unseen_s",
)

PAN = [[1, 0, -20], [0, 1, 5]]
ZOOM = [[1.02, 0, 1], [0, 1.02, -1]]
ROOT = Path(__file__).resolve().parents[2]


def run_script(source: str, timeout: float = 5.0) -> subprocess.CompletedProcess[str]:
    """Run a pool scenario with a timeout, so a deadlock fails the test instead of hanging."""
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return completed


def same(left: Tracks, right: Tracks) -> None:
    for name in FIELDS:
        a = getattr(left, name)
        b = getattr(right, name)
        assert a.dtype == b.dtype, name
        assert np.array_equal(a, b), name
        assert a.tobytes() == b.tobytes(), name


def frame(seed: int, index: int, objects: int) -> np.ndarray:
    rng = np.random.default_rng(seed * 1000 + index)
    rows: list[list[float]] = []
    for k in range(objects):
        if rng.random() < 0.12:
            continue
        x = 20.0 + 35.0 * k + (2.0 + 0.3 * (k % 3)) * index + rng.normal(0, 0.5)
        y = 15.0 + 10.0 * (k % 5) + 0.5 * index + rng.normal(0, 0.4)
        rows.append(
            [
                x,
                y,
                x + 24.0,
                y + 36.0,
                float(rng.uniform(0.05, 1.0)),
                float(k % 2),
            ]
        )
    for _ in range(index % 3):
        rows.append([rng.uniform(0, 400), rng.uniform(0, 300), 30.0, 50.0, 0.2, 1.0])
        rows[-1][2] += rows[-1][0]
        rows[-1][3] += rows[-1][1]
    if not rows:
        return np.zeros((0, 6), dtype=np.float32)
    return np.array(rows, dtype=np.float32)


def embeddings(rows: int, seed: int, index: int, dim: int = 4) -> np.ndarray:
    if rows == 0:
        return np.zeros((0, dim), dtype=np.float32)
    values = np.empty((rows, dim), dtype=np.float32)
    for row in range(rows):
        for column in range(dim):
            values[row, column] = 1.0 + ((row * 3 + column * 5 + seed + index) % 9) / 3.0
    return values


def sample_trackers() -> dict[str, Tracker]:
    return {
        "cam-0": Tracker("bytetrack"),
        "cam-1": Tracker("botsort"),
        "cam-2": Tracker("deepocsort"),
        "cam-3": Tracker("botsort", appearance=True),
    }


def add_sample_streams(pool: StreamPool) -> None:
    pool.add("cam-0", "bytetrack")
    pool.add("cam-1", "botsort")
    pool.add("cam-2", "deepocsort")
    pool.add("cam-3", "botsort", appearance=True)


def test_multi_camera_pool_matches_standalone_for_one_and_four_workers() -> None:
    rates = {"cam-0": 30.0, "cam-1": 20.0, "cam-2": 15.0, "cam-3": 10.0}
    uses_appearance = {"cam-2", "cam-3"}
    frames: dict[str, list[np.ndarray]] = {}
    cameras: dict[str, list[np.ndarray | None]] = {}
    embeddings_by_camera: dict[str, list[np.ndarray | None]] = {}
    for index, camera_id in enumerate(rates):
        frames[camera_id] = [frame(11 + index, f, 5 + index) for f in range(50)]
        cameras[camera_id] = [
            PAN
            if camera_id == "cam-1" and f % 7 == 3
            else ZOOM
            if camera_id == "cam-3" and f % 5 == 2
            else None
            for f in range(50)
        ]
        if camera_id in uses_appearance:
            embeddings_by_camera[camera_id] = [
                embeddings(len(frames[camera_id][f]), 13 + index, f) for f in range(50)
            ]
        else:
            embeddings_by_camera[camera_id] = [None] * 50

    # Standalone expected outputs, one tracker per camera, in its own frame order.
    expected: dict[str, list[Tracks]] = {}
    expected_stats: dict[str, Any] = {}
    for camera_id, tracker in sample_trackers().items():
        outputs = []
        dt = 1.0 / rates[camera_id]
        for f, dets in enumerate(frames[camera_id]):
            outputs.append(
                tracker.update(
                    dets,
                    timestamp=f * dt,
                    camera=cameras[camera_id][f],
                    embeddings=embeddings_by_camera[camera_id][f],
                )
            )
        expected[camera_id] = outputs
        expected_stats[camera_id] = tracker.stats

    # Interleaved arrival order, as if cameras streamed at their marked rates.
    events = [(f / rates[camera_id], camera_id, f) for camera_id in rates for f in range(50)]
    events.sort()

    for workers in (1, 4):
        with StreamPool(workers=workers) as pool:
            add_sample_streams(pool)
            futures: dict[str, list[Future[Tracks]]] = {camera_id: [] for camera_id in rates}
            for _, camera_id, f in events:
                futures[camera_id].append(
                    pool.submit(
                        camera_id,
                        frames[camera_id][f],
                        timestamp=f / rates[camera_id],
                        camera=cameras[camera_id][f],
                        embeddings=embeddings_by_camera[camera_id][f],
                    )
                )
            for camera_id in rates:
                for f, future in enumerate(futures[camera_id]):
                    result = future.result()
                    same(result, expected[camera_id][f])
                removed = pool.remove(camera_id)
                assert removed.stats == expected_stats[camera_id]
                assert camera_id not in pool
            assert len(pool) == 0
            assert pool.streams == ()


def test_fast_camera_does_not_wait_for_slow_callback() -> None:
    entered = threading.Event()
    release = threading.Event()

    def slow_callback(tracks: Any, dets: Any, pairs: Any) -> Any:
        entered.set()
        assert release.wait(timeout=5.0)
        return np.ones(len(pairs), dtype=np.float32)

    slow_config = Config(
        scores=ScoreLevels(strong=0.5, weak=0.5),
        stages=[Match(similarity=IoU() * Custom(slow_callback), min_similarity=0.2)],
    )
    slow_tracker = Tracker(slow_config, fps=30)
    box_a = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
    box_b = np.array([[1, 0, 11, 10, 0.9, 0]], dtype=np.float32)

    with StreamPool(workers=2, fps=30) as pool:
        pool.add("slow", slow_tracker)
        pool.add("fast", "bytetrack", confirm_hits=1)
        # The first slow frame starts a track; the second enters the callback.
        pool.submit("slow", box_a).result()
        slow_future = pool.submit("slow", box_b)
        try:
            assert entered.wait(timeout=5.0)
            fast_future = pool.submit("fast", box_a)
            fast_result = fast_future.result(timeout=5.0)
            assert fast_result.ids.tolist() == [1]
            assert not slow_future.done()
            release.set()
            slow_result = slow_future.result(timeout=5.0)
            assert slow_result.ids.tolist() == [1]
        finally:
            release.set()


def test_same_stream_burst_keeps_fifo_order_and_never_collides() -> None:
    frames = [frame(7, f, 6) for f in range(120)]
    standalone = Tracker("bytetrack", fps=30)
    expected = [standalone.update(dets) for dets in frames]
    with StreamPool("bytetrack", workers=4, fps=30) as pool:
        pool.add("cam")
        futures = [pool.submit("cam", dets) for dets in frames]
        for f, future in enumerate(futures):
            same(future.result(), expected[f])
        removed = pool.remove("cam")
        assert removed.stats == standalone.stats


def test_errors_in_one_frame_do_not_break_the_stream_or_pool() -> None:
    good = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
    moved = np.array([[1, 0, 11, 10, 0.9, 0]], dtype=np.float32)
    bad = np.array([[0, 0, 0, 0, 0.9, 0]], dtype=np.float32)
    with StreamPool("bytetrack", workers=2, confirm_hits=1) as pool:
        pool.add("cam")
        pool.add("other")
        assert pool.submit("cam", good, timestamp=0.0).result().ids.tolist() == [1]
        with pytest.raises(ValueError, match="not a valid box"):
            pool.submit("cam", bad, timestamp=0.1).result()
        with pytest.raises(ValueError, match="not after the previous frame"):
            pool.submit("cam", moved, timestamp=0.0).result()
        assert pool.submit("cam", moved, timestamp=0.1).result().ids.tolist() == [1]
        assert pool.submit("other", good, timestamp=0.0).result().ids.tolist() == [1]


def test_add_remove_tracker_streams_and_defaults() -> None:
    pool = StreamPool("bytetrack", workers=2, strong_score=0.5, confirm_hits=1)
    try:
        assert len(pool) == 0
        assert pool.streams == ()
        assert "cam" not in pool
        with pytest.raises(KeyError):
            pool.tracker("cam")
        with pytest.raises(KeyError):
            pool.remove("cam")
        with pytest.raises(KeyError):
            pool.submit("cam", np.zeros((0, 6), np.float32), timestamp=0.0)

        pool.add("b")
        pool.add("a", "bytetrack", strong_score=0.7)
        assert pool.streams == ("a", "b")
        assert len(pool) == 2
        assert "a" in pool
        assert "missing" not in pool
        assert 3 not in pool
        assert pool.tracker("a").config.scores.strong == 0.7
        assert pool.tracker("b").config.scores.strong == 0.5

        own = Tracker("ocsort")
        pool.add("c", own)
        assert pool.tracker("c") is own
        with pytest.raises(ValueError, match="already in the pool"):
            pool.add("a")

        # Queued frames finish before remove returns the tracker.
        good = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
        first = pool.submit("b", good, timestamp=0.0)
        second = pool.submit("b", good, timestamp=0.1)
        removed = pool.remove("b")
        assert removed is not own
        assert first.result().ids.tolist() == [1]
        assert second.result().ids.tolist() == [1]
        assert "b" not in pool
    finally:
        pool.close()


def test_pool_without_default_config_needs_per_stream_config() -> None:
    with StreamPool(workers=1) as pool:
        with pytest.raises(ValueError, match="config"):
            pool.add("cam")
        with pytest.raises(ConfigError):
            pool.add("bad", "not-a-preset")
        owned = Tracker("bytetrack")
        pool.add("cam", owned)
        assert pool.tracker("cam") is owned
        with pytest.raises(ValueError, match="override"):
            pool.add("other", Tracker("bytetrack"), strong_score=0.5)
    # Explicit close and submitting afterwards.
    pool = StreamPool("bytetrack", workers=2, confirm_hits=1)
    pool.add("cam")
    good = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
    pending = pool.submit("cam", good, timestamp=0.0)
    pool.close()
    assert pending.result().ids.tolist() == [1]
    with pytest.raises(RuntimeError, match="closed"):
        pool.submit("cam", good, timestamp=1.0)
    with pytest.raises(RuntimeError, match="closed"):
        pool.add("other")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"workers": 0}, "workers must be at least 1"),
        ({"workers": -2}, "workers must be at least 1"),
        ({"workers": True}, "workers must be a whole number"),
        ({"workers": 1.5}, "workers must be a whole number"),
        ({"workers": "2"}, "workers must be a whole number"),
        ({"fps": 0}, "fps must be above 0"),
        ({"fps": -1}, "fps must be"),
        ({"invalid": "ignore"}, "invalid must be"),
        ({"on_bad_time": "ignore"}, "on_bad_time must be"),
        ({"include": ("confirmed",)}, "include must hold only"),
        ({"image_size": (640,)}, "image_size must be"),
    ],
)
def test_bad_pool_options(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        StreamPool("bytetrack", **kwargs)


def test_context_manager_and_as_completed() -> None:
    frames = [frame(21, f, 4) for f in range(12)]
    expected_tracker = Tracker("bytetrack", fps=30)
    expected = [expected_tracker.update(dets) for dets in frames]
    with StreamPool("bytetrack", workers=2, fps=30) as pool:
        pool.add("a")
        pool.add("b")
        futures = {pool.submit("a", dets) for dets in frames}
        done = list(pool.as_completed(futures))
        assert len(done) == len(frames)
        by_result = {id(f.result()): f for f in done}
        assert len(by_result) == len(frames)
        # Each stream's own order matches its standalone tracker.
        ordered = [pool.submit("b", dets) for dets in frames]
        for f, future in enumerate(ordered):
            same(future.result(), expected[f])


def test_same_stream_next_frame_waits_for_completion_callback() -> None:
    gate = threading.Event()
    entered = threading.Event()
    release = threading.Event()

    class Slow(Tracker):
        def update(self, *args: Any, **kwargs: Any) -> Tracks:
            assert gate.wait(timeout=5.0)
            return super().update(*args, **kwargs)

    good = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
    with StreamPool(workers=2) as pool:
        pool.add("a", Slow("sort", fps=30))
        first = pool.submit("a", good)

        def done(_: Future[Tracks]) -> None:
            entered.set()
            assert release.wait(timeout=5.0)

        first.add_done_callback(done)
        second = pool.submit("a", good)
        gate.set()
        try:
            assert entered.wait(timeout=2.0)
            assert not second.done()
        finally:
            release.set()
        assert first.result(timeout=2.0).ids.tolist() == []
        assert second.result(timeout=2.0).ids.tolist() == [1]


def test_busy_stream_does_not_monopolize_a_worker() -> None:
    run_script(
        """
        from threading import Event
        from tracky import StreamPool, Tracker

        gate = Event()
        order = []

        class Blocked(Tracker):
            def update(self, *a, **kw):
                gate.wait(timeout=5.0)
                order.append("A")
                return super().update(*a, **kw)

        class Other(Tracker):
            def update(self, *a, **kw):
                order.append("B")
                return super().update(*a, **kw)

        p = StreamPool(workers=1)
        try:
            p.add("a", Blocked("sort", fps=30))
            p.add("b", Other("sort", fps=30))
            futures = [p.submit("a", []), p.submit("b", [])]
            futures.extend(p.submit("a", []) for _ in range(5))
            gate.set()
            for future in futures:
                future.result(timeout=5.0)
        finally:
            p.close()

        assert order == ["A", "B", "A", "A", "A", "A", "A"], order
        """
    )


def test_new_stream_waits_at_most_one_more_frame() -> None:
    order: list[str] = []
    second_started = threading.Event()
    release_second = threading.Event()

    class Controlled(Tracker):
        def update(self, *args: Any, **kwargs: Any) -> Tracks:
            order.append("A")
            if len(order) == 2:
                second_started.set()
                assert release_second.wait(timeout=5.0)
            return super().update(*args, **kwargs)

    class Other(Tracker):
        def update(self, *args: Any, **kwargs: Any) -> Tracks:
            order.append("B")
            return super().update(*args, **kwargs)

    box = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
    pool = StreamPool(workers=1, fps=30)
    try:
        pool.add("a", Controlled("sort", fps=30))
        pool.add("b", Other("sort", fps=30))
        a_futures = [pool.submit("a", box) for _ in range(5)]
        assert second_started.wait(timeout=2.0)
        b_future = pool.submit("b", box)
        release_second.set()
        for future in (*a_futures, b_future):
            future.result(timeout=5.0)
    finally:
        release_second.set()
        pool.close()
    assert order == ["A", "A", "B", "A", "A", "A"]


def test_close_wait_false_finishes_queued_frames_for_all_streams() -> None:
    gate = threading.Event()

    class Slow(Tracker):
        def update(self, *args: Any, **kwargs: Any) -> Tracks:
            assert gate.wait(timeout=5.0)
            return super().update(*args, **kwargs)

    box = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
    pool = StreamPool(workers=2, fps=30)
    try:
        for name in ("a", "b", "c"):
            pool.add(name, Slow("sort", fps=30, confirm_hits=1))
        futures = [pool.submit(name, box) for name in ("a", "b", "c") for _ in range(5)]
        pool.close(wait=False)
        gate.set()
        for future in futures:
            assert future.result(timeout=5.0).ids.tolist() == [1]
        with pytest.raises(RuntimeError, match="closed"):
            pool.submit("a", box)
    finally:
        gate.set()
        pool.close()


def test_queued_frames_finish_at_interpreter_exit_without_close() -> None:
    completed = run_script(
        """
        import atexit
        from threading import Event

        total = 12
        done = []

        def report():
            print(f"completed={len(done)}", flush=True)

        atexit.register(report)

        from tracky import StreamPool, Tracker

        gate = Event()

        class Slow(Tracker):
            def update(self, *a, **kw):
                gate.wait(timeout=5.0)
                return super().update(*a, **kw)

        p = StreamPool("bytetrack", workers=2, fps=30, confirm_hits=1)
        p.add("a")
        futures = [p.submit("a", [[0, 0, 10, 10, 0.9, 0]]) for _ in range(total)]
        for future in futures:
            future.add_done_callback(lambda _: done.append(1))

        def release():
            gate.set()

        atexit.register(release)
        """
    )
    assert "completed=12" in completed.stdout, completed.stdout + completed.stderr


def test_dropped_pool_starts_no_worker_threads() -> None:
    before = {t.ident for t in threading.enumerate() if t.name.startswith("tracky-pool")}
    pools = [StreamPool("bytetrack", workers=2) for _ in range(5)]
    del pools
    after = {t.ident for t in threading.enumerate() if t.name.startswith("tracky-pool")}
    assert after == before


def test_callback_can_remove_its_own_stream() -> None:
    run_script(
        """
        from threading import Event
        from tracky import StreamPool, Tracker

        gate = Event()

        class Slow(Tracker):
            def update(self, *a, **kw):
                gate.wait(timeout=5.0)
                return super().update(*a, **kw)

        p = StreamPool(workers=1)
        p.add("a", Slow("sort", fps=30))
        f = p.submit("a", [[0, 0, 10, 10, 0.9, 0]])
        returned = Event()
        removed = []

        def done(_):
            removed.append(p.remove("a"))
            returned.set()

        f.add_done_callback(done)
        gate.set()
        assert returned.wait(timeout=2.0), "remove() in a completion callback did not return"
        assert f.result(timeout=2.0).ids.tolist() == []
        assert len(removed) == 1
        assert "a" not in p
        p.close()
        """
    )


def test_callback_can_remove_another_idle_stream() -> None:
    run_script(
        """
        from threading import Event
        from tracky import StreamPool, Tracker

        gate = Event()

        class Slow(Tracker):
            def update(self, *a, **kw):
                gate.wait(timeout=5.0)
                return super().update(*a, **kw)

        p = StreamPool(workers=2)
        p.add("a", Slow("sort", fps=30))
        p.add("b", "sort")
        f = p.submit("a", [[0, 0, 10, 10, 0.9, 0]])
        returned = Event()
        removed = []

        def done(_):
            removed.append(p.remove("b"))
            returned.set()

        f.add_done_callback(done)
        gate.set()
        assert returned.wait(timeout=2.0), "remove() in a completion callback did not return"
        assert len(removed) == 1
        assert "b" not in p
        assert f.result(timeout=2.0).ids.tolist() == []
        p.close()
        """
    )


def test_callback_remove_with_queued_frames_raises_without_changing_pool() -> None:
    run_script(
        """
        from threading import Event
        from tracky import StreamPool, Tracker

        gate = Event()

        class Slow(Tracker):
            def update(self, *a, **kw):
                gate.wait(timeout=5.0)
                return super().update(*a, **kw)

        p = StreamPool(workers=1)
        p.add("a", Slow("sort", fps=30))
        first = p.submit("a", [[0, 0, 10, 10, 0.9, 0]])
        second = p.submit("a", [[1, 0, 11, 10, 0.9, 0]])
        errors = []
        returned = Event()

        def done(_):
            try:
                p.remove("a")
            except RuntimeError as error:
                errors.append(str(error))
            finally:
                returned.set()

        first.add_done_callback(done)
        gate.set()
        assert returned.wait(timeout=2.0), "remove() in a completion callback did not return"
        assert errors and "queued" in errors[0].lower(), errors
        assert "a" in p
        assert second.result(timeout=2.0).ids.tolist() == [1]
        p.remove("a")
        p.close()
        """
    )


def test_mutual_remove_from_callbacks_never_deadlocks() -> None:
    run_script(
        """
        from threading import Event
        from tracky import StreamPool, Tracker

        gate = Event()

        class Slow(Tracker):
            def update(self, *a, **kw):
                gate.wait(timeout=5.0)
                return super().update(*a, **kw)

        p = StreamPool(workers=2)
        p.add("a", Slow("sort", fps=30))
        p.add("b", Slow("sort", fps=30))
        first = p.submit("a", [[0, 0, 10, 10, 0.9, 0]])
        second = p.submit("b", [[0, 0, 10, 10, 0.9, 0]])
        entered_a = Event()
        entered_b = Event()
        finished_a = Event()
        finished_b = Event()
        errors = []

        def make(other, entered, peer, finished):
            def done(_):
                try:
                    entered.set()
                    assert peer.wait(timeout=2.0)
                    p.remove(other)
                except RuntimeError as error:
                    errors.append(str(error))
                finally:
                    finished.set()

            return done

        first.add_done_callback(make("b", entered_a, entered_b, finished_a))
        second.add_done_callback(make("a", entered_b, entered_a, finished_b))
        gate.set()
        assert finished_a.wait(timeout=2.0), "callback a did not return"
        assert finished_b.wait(timeout=2.0), "callback b did not return"
        assert 1 <= len(errors) <= 2, errors
        assert all("deadlock" in error.lower() for error in errors), errors
        p.close()
        """
    )


def test_callback_cannot_close_pool_with_wait() -> None:
    run_script(
        """
        from threading import Event
        from tracky import StreamPool, Tracker

        gate = Event()

        class Slow(Tracker):
            def update(self, *a, **kw):
                gate.wait(timeout=5.0)
                return super().update(*a, **kw)

        p = StreamPool(workers=1)
        p.add("a", Slow("sort", fps=30))
        f = p.submit("a", [[0, 0, 10, 10, 0.9, 0]])
        errors = []
        returned = Event()

        def done(_):
            try:
                p.close()
            except RuntimeError as error:
                errors.append(str(error))
            finally:
                returned.set()

        f.add_done_callback(done)
        gate.set()
        assert returned.wait(timeout=2.0), "close() in a completion callback did not return"
        assert errors and "deadlock" in errors[0].lower(), errors
        assert "a" in p
        p.close()
        """
    )


@pytest.mark.parametrize("target", ["a", "b"])
def test_callback_cannot_update_and_wait(target: str) -> None:
    run_script(
        f"""
        from threading import Event
        from tracky import StreamPool, Tracker

        gate = Event()

        class Slow(Tracker):
            def update(self, *a, **kw):
                gate.wait(timeout=5.0)
                return super().update(*a, **kw)

        box = [[0, 0, 10, 10, 0.9, 0]]
        p = StreamPool(workers=1)
        p.add("a", Slow("sort", fps=30))
        p.add("b", "sort")
        f = p.submit("a", box)
        errors = []
        returned = Event()

        def done(_):
            try:
                p.update({target!r}, box)
            except RuntimeError as error:
                errors.append(str(error))
            finally:
                returned.set()

        f.add_done_callback(done)
        gate.set()
        assert returned.wait(timeout=2.0), "update() in a completion callback did not return"
        assert errors and "deadlock" in errors[0].lower(), errors
        assert p.tracker("b").stats.frames == 0
        p.update("a", box)
        assert p.tracker("a").stats.frames == 2
        p.close()
        """
    )


def test_remove_pops_stream_before_waiting() -> None:
    gate = threading.Event()

    class Slow(Tracker):
        def update(self, *args: Any, **kwargs: Any) -> Tracks:
            assert gate.wait(timeout=5.0)
            return super().update(*args, **kwargs)

    good = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
    pool = StreamPool(workers=1, fps=30)
    try:
        pool.add("a", Slow("sort", fps=30))
        first = pool.submit("a", good)
        removed: list[Tracker] = []
        remover = threading.Thread(target=lambda: removed.append(pool.remove("a")))
        remover.start()
        try:
            deadline = time.monotonic() + 2.0
            while "a" in pool and time.monotonic() < deadline:
                time.sleep(0.01)
            assert "a" not in pool, "remove() kept the stream in the pool while waiting"
            with pytest.raises(KeyError):
                pool.submit("a", good)
        finally:
            gate.set()
        remover.join(timeout=2.0)
        assert not remover.is_alive()
        assert len(removed) == 1
        first.result(timeout=2.0)
    finally:
        gate.set()
        pool.close()


def test_remove_during_custom_match_raises_and_leaves_stream() -> None:
    errors: list[str] = []
    pool: StreamPool

    def probe(tracks: Any, dets: Any, pairs: Any) -> Any:
        try:
            pool.remove("a")
        except RuntimeError as error:
            errors.append(str(error))
        return np.ones(len(pairs), dtype=np.float32)

    config = Config(
        scores=ScoreLevels(strong=0.5, weak=0.5),
        stages=[Match(similarity=IoU() * Custom(probe), min_similarity=0.2)],
    )
    pool = StreamPool(config, workers=1, fps=30)
    try:
        pool.add("a")
        box_a = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
        box_b = np.array([[1, 0, 11, 10, 0.9, 0]], dtype=np.float32)
        pool.submit("a", box_a).result(timeout=5.0)
        pool.submit("a", box_b).result(timeout=5.0)
        assert errors, "remove() inside update did not raise"
        assert all("deadlock" in error.lower() for error in errors), errors
        assert "a" in pool
    finally:
        pool.close()
