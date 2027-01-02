"""A pool of independent tracking streams on a shared set of worker threads."""

from __future__ import annotations

import operator
import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import as_completed as _as_completed
from threading import Condition, get_ident
from types import TracebackType
from typing import Any, Literal, Self, cast

import numpy.typing as npt

from tracky.config import Config, ConfigError, _number, _sequence
from tracky.tracker import Include, Invalid, OnBadTime, Tracker
from tracky.tracks import Tracks

__all__ = ["StreamPool"]

_State = Literal["tentative", "lost"]
_Include = tuple[_State, ...]
_Job = tuple[tuple[Any, ...], dict[str, Any], Future[Tracks]]


class _Stream:
    """One stream's tracker and the frames waiting for it."""

    __slots__ = ("callbacks", "draining", "queue", "thread", "tracker")

    def __init__(self, tracker: Tracker) -> None:
        self.tracker = tracker
        self.queue: deque[_Job] = deque()
        self.draining = False
        self.thread: int | None = None
        self.callbacks = False


class StreamPool:
    """Tracks several independent streams on a shared pool of worker threads.

    Frames of one stream run in the order they were submitted, one at a time, so a
    stream's output is identical for any number of workers. Frames of different
    streams run concurrently, so one slow camera never holds up another.

    Pass a default config to create streams with `add(stream_id)`, or pass a config,
    preset name or `Tracker` to each `add` call. Use the pool as a context manager or
    call `close()` when done.

    Args:
        config: the default `Config` or preset name for streams added without a
            config, or ``None`` if every stream will be given its own config.
        workers: number of worker threads. Defaults to ``os.cpu_count() or 1``. Must
            be at least 1.
        fps: frames per second for every stream, as in `Tracker`.
        invalid: ``"raise"`` or ``"drop"``, as in `Tracker`.
        on_bad_time: ``"raise"`` or ``"skip"``, as in `Tracker`.
        include: states returned besides confirmed, as in `Tracker`.
        image_size: ``(width, height)`` for every stream, as in `Tracker`.
        **options: preset options for the default config, as in `Tracker`. Only with
            a preset name as `config`.

    Raises:
        ConfigError: an unknown preset or option, or a value that is not allowed.
    """

    def __init__(
        self,
        config: Config | str | None = None,
        *,
        workers: int | None = None,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        **options: Any,  # noqa: ANN401
    ) -> None:
        """Check the options and start the worker threads."""
        if workers is None:
            count = os.cpu_count() or 1
        else:
            if isinstance(workers, bool):
                raise ConfigError(f"workers must be a whole number, got {workers!r}")
            try:
                count = operator.index(workers)
            except TypeError:
                raise ConfigError(f"workers must be a whole number, got {workers!r}") from None
        if count < 1:
            raise ConfigError(f"workers must be at least 1, got {count}")
        checked_fps = _checked_fps(fps)
        if invalid not in ("raise", "drop"):
            raise ConfigError(f"invalid must be 'raise' or 'drop', got {invalid!r}")
        if on_bad_time not in ("raise", "skip"):
            raise ConfigError(f"on_bad_time must be 'raise' or 'skip', got {on_bad_time!r}")
        states = (include,) if isinstance(include, str) else tuple(include)
        if isinstance(include, str) or any(s not in ("tentative", "lost") for s in states):
            raise ConfigError(
                "include must hold only 'tentative' and 'lost' (confirmed tracks are always "
                f"returned), got {include!r}"
            )
        checked_include = cast("_Include", states)
        checked_image_size = None if image_size is None else _image_size(image_size)
        if config is not None:
            _build_tracker(
                config,
                fps=checked_fps,
                invalid=invalid,
                on_bad_time=on_bad_time,
                include=checked_include,
                image_size=checked_image_size,
                options=options,
            )
        elif options:
            raise ConfigError(f"option {next(iter(options))!r} needs a preset name")
        self._default_config = config
        self._default_options = dict(options)
        self._fps = checked_fps
        self._invalid = invalid
        self._on_bad_time = on_bad_time
        self._include = checked_include
        self._image_size = checked_image_size
        self._condition = Condition()
        self._closed = False
        self._streams: dict[str, _Stream] = {}
        self._worker_threads: set[int] = set()
        self._pending_tasks = 0
        self._executor = ThreadPoolExecutor(max_workers=count, thread_name_prefix="tracky-pool")

    @property
    def streams(self) -> tuple[str, ...]:
        """The ids of the streams in the pool, sorted."""
        with self._condition:
            return tuple(sorted(self._streams))

    def __contains__(self, stream_id: object) -> bool:
        """Whether `stream_id` is in the pool."""
        return isinstance(stream_id, str) and self._contains(stream_id)

    def _contains(self, stream_id: str) -> bool:
        with self._condition:
            return stream_id in self._streams

    def __len__(self) -> int:
        """Number of streams in the pool."""
        with self._condition:
            return len(self._streams)

    def add(
        self,
        stream_id: str,
        config: Config | str | Tracker | None = None,
        **overrides: Any,  # noqa: ANN401
    ) -> None:
        """Add a stream and make its tracker.

        Args:
            stream_id: a name that is not in the pool yet.
            config: the stream's `Config`, preset name or `Tracker`, or ``None`` to
                use the pool's default config.
            **overrides: preset options or values replacing the pool's default
                options for this stream.

        Raises:
            ValueError: `stream_id` is already in the pool, the pool has no default
                config and none was given, or overrides were given with a `Tracker`.
            ConfigError: the config or its options are invalid.
            RuntimeError: the pool is closed.
        """
        with self._condition:
            if self._closed:
                raise RuntimeError("StreamPool is closed")
            if stream_id in self._streams:
                raise ValueError(f"stream {stream_id!r} is already in the pool")
            tracker = self._create_tracker(stream_id, config, overrides)
            self._streams[stream_id] = _Stream(tracker)

    def _create_tracker(
        self,
        stream_id: str,
        config: Config | str | Tracker | None,
        overrides: dict[str, Any],
    ) -> Tracker:
        if isinstance(config, Tracker):
            if overrides:
                raise ValueError(
                    "override options cannot be given with a Tracker; configure the "
                    "tracker directly"
                )
            return config
        if config is None:
            default = self._default_config
            if default is None:
                raise ValueError(
                    f"stream {stream_id!r} needs a config: the pool has no default config"
                )
            options = {**self._default_options, **overrides}
            return self._build_tracker(default, options)
        return self._build_tracker(config, dict(overrides))

    def _build_tracker(self, config: Config | str, options: dict[str, Any]) -> Tracker:
        return _build_tracker(
            config,
            fps=self._fps,
            invalid=self._invalid,
            on_bad_time=self._on_bad_time,
            include=self._include,
            image_size=self._image_size,
            options=options,
        )

    def remove(self, stream_id: str) -> Tracker:
        """Wait for a stream's queued frames to finish, remove it and return its tracker.

        From a worker thread of the pool, never waits: the stream must be idle, or be
        this thread's own stream with only its completion callbacks left and no queued
        frames. Otherwise it raises `RuntimeError` and leaves the pool unchanged.

        Raises:
            KeyError: `stream_id` is not in the pool.
            RuntimeError: called from a worker thread while the stream is busy, or on
                this thread's own stream before its completion callbacks start or while
                more frames are queued.
        """
        with self._condition:
            tid = get_ident()
            if tid in self._worker_threads:
                stream = self._streams.get(stream_id)
                if stream is None:
                    raise KeyError(stream_id)
                idle = not stream.draining and not stream.queue
                own_callbacks = stream.thread == tid and stream.callbacks and not stream.queue
                if not idle and not own_callbacks:
                    if stream.thread == tid and stream.callbacks:
                        raise RuntimeError(
                            f"cannot remove stream {stream_id!r} from its own completion "
                            "callback: frames are still queued and waiting for them would "
                            "deadlock"
                        )
                    raise RuntimeError(
                        f"cannot remove stream {stream_id!r} from a worker thread while it "
                        "is busy: waiting would deadlock"
                    )
                del self._streams[stream_id]
                return stream.tracker
            stream = self._streams.pop(stream_id, None)
            if stream is None:
                raise KeyError(stream_id)
            while stream.draining or stream.queue:
                self._condition.wait()
            return stream.tracker

    def tracker(self, stream_id: str) -> Tracker:
        """The tracker of `stream_id`.

        Raises:
            KeyError: `stream_id` is not in the pool.
        """
        with self._condition:
            stream = self._streams.get(stream_id)
            if stream is None:
                raise KeyError(stream_id)
            return stream.tracker

    def submit(
        self,
        stream_id: str,
        detections: npt.ArrayLike | None = None,
        *,
        boxes: npt.ArrayLike | None = None,
        scores: npt.ArrayLike | None = None,
        class_ids: npt.ArrayLike | None = None,
        timestamp: float | None = None,
        camera: npt.ArrayLike | None = None,
        embeddings: npt.ArrayLike | None = None,
        image: object = None,
        embedder: Callable[..., Any] | None = None,
    ) -> Future[Tracks]:
        """Queue a frame for `stream_id` and return at once.

        The arguments are the same as `Tracker.update`. Frames of one stream are
        tracked in submission order; frames of other streams run in parallel. Input
        arrays must not be written to until the returned future is done.

        Returns:
            A standard ``Future`` whose ``result()`` is the frame's `Tracks`, or
            raises the error from `Tracker.update`.

        Completion callbacks run on the worker thread. A completion callback must not
        wait on other futures of this pool.

        Raises:
            KeyError: `stream_id` is not in the pool.
            RuntimeError: the pool is closed.
        """
        args: tuple[Any, ...] = (detections,)
        kwargs: dict[str, Any] = {
            "boxes": boxes,
            "scores": scores,
            "class_ids": class_ids,
            "timestamp": timestamp,
            "camera": camera,
            "embeddings": embeddings,
            "image": image,
            "embedder": embedder,
        }
        future: Future[Tracks] = Future()
        with self._condition:
            if self._closed:
                raise RuntimeError("StreamPool is closed")
            stream = self._streams.get(stream_id)
            if stream is None:
                raise KeyError(stream_id)
            stream.queue.append((args, kwargs, future))
            if not stream.draining:
                stream.draining = True
                self._pending_tasks += 1
                try:
                    self._executor.submit(self._drain, stream)
                except BaseException:
                    self._pending_tasks -= 1
                    raise
        return future

    def _drain(self, stream: _Stream) -> None:
        """Track frames of a stream, handing off when another stream waits."""
        tid = get_ident()
        with self._condition:
            self._pending_tasks -= 1
            if not stream.queue:
                stream.draining = False
                self._condition.notify_all()
                return
            args, kwargs, future = stream.queue.popleft()
            stream.thread = tid
            self._worker_threads.add(tid)
        while True:
            try:
                if future.set_running_or_notify_cancel():
                    try:
                        result = stream.tracker.update(*args, **kwargs)
                    except BaseException as error:
                        stream.callbacks = True
                        future.set_exception(error)
                    else:
                        stream.callbacks = True
                        future.set_result(result)
            except BaseException:
                with self._condition:
                    stream.callbacks = False
                    stream.thread = None
                    self._worker_threads.discard(tid)
                raise
            with self._condition:
                stream.callbacks = False
                if not stream.queue:
                    stream.thread = None
                    self._worker_threads.discard(tid)
                    stream.draining = False
                    self._condition.notify_all()
                    return
                if self._pending_tasks == 0:
                    args, kwargs, future = stream.queue.popleft()
                    continue
                stream.thread = None
                self._worker_threads.discard(tid)
                self._pending_tasks += 1
            try:
                self._executor.submit(self._drain, stream)
                return
            except RuntimeError:
                # The executor is shutting down; finish this stream in this task.
                with self._condition:
                    self._pending_tasks -= 1
                    args, kwargs, future = stream.queue.popleft()
                    stream.thread = tid
                    self._worker_threads.add(tid)
                continue

    def update(
        self,
        stream_id: str,
        detections: npt.ArrayLike | None = None,
        *,
        boxes: npt.ArrayLike | None = None,
        scores: npt.ArrayLike | None = None,
        class_ids: npt.ArrayLike | None = None,
        timestamp: float | None = None,
        camera: npt.ArrayLike | None = None,
        embeddings: npt.ArrayLike | None = None,
        image: object = None,
        embedder: Callable[..., Any] | None = None,
    ) -> Tracks:
        """Submit a frame for `stream_id` and wait for its tracks.

        The arguments are the same as `Tracker.update`. Input arrays must not be
        written to until this call returns.

        Raises:
            KeyError: `stream_id` is not in the pool.
            RuntimeError: the pool is closed, or this was called from a worker thread
                of the pool, where waiting could deadlock.
            ValueError: the frame or time was rejected.
        """
        with self._condition:
            if get_ident() in self._worker_threads:
                raise RuntimeError(
                    "cannot call StreamPool.update from a worker thread: waiting for the "
                    "frame could deadlock; use submit() instead"
                )
        return self.submit(
            stream_id,
            detections,
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            timestamp=timestamp,
            camera=camera,
            embeddings=embeddings,
            image=image,
            embedder=embedder,
        ).result()

    def as_completed(self, futures: Iterable[Future[Tracks]]) -> Iterator[Future[Tracks]]:
        """Yield futures as they finish, like `concurrent.futures.as_completed`."""
        return _as_completed(futures)

    def close(self, wait: bool = True) -> None:
        """Stop accepting frames and shut down the workers.

        Args:
            wait: wait for queued frames to finish before returning. With ``False``
                they keep running on the worker threads.

        Raises:
            RuntimeError: called with ``wait=True`` from a worker thread of the pool,
                which would deadlock.
        """
        with self._condition:
            if wait and get_ident() in self._worker_threads:
                raise RuntimeError(
                    "cannot close StreamPool with wait=True from a worker thread: "
                    "this would deadlock"
                )
            self._closed = True
        self._executor.shutdown(wait=wait)

    def __enter__(self) -> Self:
        """Enter a ``with`` block."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the pool at the end of a ``with`` block."""
        self.close()


def _checked_fps(fps: float | None) -> float | None:
    if fps is None:
        return None
    value = _number("fps", fps, 0.0)
    if value == 0:
        raise ConfigError("fps must be above 0, got 0")
    return value


def _image_size(value: object) -> tuple[float, float]:
    sizes = _sequence("image_size", value)
    if len(sizes) != 2:
        raise ConfigError(f"image_size must be (width, height), got {value!r}")
    width, height = (_number("image_size", size, 0.0) for size in sizes)
    if not width or not height:
        raise ConfigError(f"image_size must be above 0, got {value!r}")
    return width, height


def _build_tracker(
    config: Config | str,
    *,
    fps: float | None,
    invalid: Invalid,
    on_bad_time: OnBadTime,
    include: _Include,
    image_size: tuple[float, float] | None,
    options: dict[str, Any],
) -> Tracker:
    """Construct a `Tracker`, forwarding preset options despite the overloads."""
    factory: Any = Tracker
    return cast(
        "Tracker",
        factory(
            config,
            fps=fps,
            invalid=invalid,
            on_bad_time=on_bad_time,
            include=include,
            image_size=image_size,
            **options,
        ),
    )
