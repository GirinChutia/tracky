"""The tracker: checks and converts input, and runs the native engine."""

import math
import os
from collections.abc import Callable, Sequence
from typing import Any, Literal, Self, cast, overload

import numpy as np
import numpy.typing as npt

from tracky import _core
from tracky.config import (
    AppearanceBonus,
    AppearanceFloor,
    AverageVelocity,
    ClassOverride,
    Confidence,
    Config,
    ConfigError,
    ConstantVelocity,
    Custom,
    Direction,
    Geometry,
    IoU,
    Mahalanobis,
    Shape,
    _number,
    _sequence,
    uses_appearance,
    uses_custom,
)
from tracky.presets import PRESETS
from tracky.tracks import Stats, Tracks

__all__ = ["Tracker"]

Invalid = Literal["raise", "drop"]
OnBadTime = Literal["raise", "skip"]
Include = Sequence[Literal["tentative", "lost"]]

_FLOAT32 = np.dtype(np.float32)
_DETECTION_BITS = {"strong": 1, "weak": 2, "any": 3}
_STATE_BITS = {"tentative": 1, "confirmed": 2, "lost": 4, "reentry": 8}
_TERM_KINDS = {"IoU": 0, "Score": 1, "BBSI": 3, "Appearance": 4, "HeightOverlap": 5}
_LAST_SEEN_IOU = 2
_CUSTOM_TERM = 6
# The largest float32 below 1. A higher limit would round to 1, and a similarity is
# above one exactly if it is above the other.
_HIGHEST_MIN_SIMILARITY = 1 - 2**-24
_MOST_EMBEDDING_WIDTH = 8192
_UNSET = object()


class Tracker:
    """Tracks the objects of one video stream.

    Args:
        config: a `Config`, or the name of a preset: ``"boosttrack"``, ``"botsort"``,
            ``"bytetrack"``, ``"cbiou"``, ``"deepocsort"``, ``"hybridsort"``, ``"ocsort"``,
            ``"sfsort"``, ``"sort"``, ``"tracktrack"`` or ``"tracky"``.
        fps: frames per second, above 0. With it, call `update` for every frame,
            including empty ones, and pass no timestamps.
        invalid: ``"raise"`` on an invalid detection, or ``"drop"`` and count it.
        on_bad_time: ``"raise"`` on a timestamp that does not advance, or ``"skip"``
            that frame.
        include: states returned besides confirmed: ``"tentative"``, ``"lost"``.
        image_size: ``(width, height)`` of the frames in pixels, both above 0. Needed
            if the config's ``edge_margin`` is above 0, as in ``"sfsort"``. Border
            re-entry (``reentry_unseen_s`` above 0, as in ``"tracky"``) stays off
            without it rather than raising.
        **options: the preset's keyword arguments, only with a preset name. See
            `tracky.presets`.

    Raises:
        ConfigError: an unknown preset or option, or a value that is not allowed.
    """

    @overload
    def __init__(
        self,
        config: Literal["sort"],
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        min_score: float = 0.5,
        min_iou: float = 0.3,
        confirm_hits: int = 2,
        max_unseen_s: float = 0.0,
        same_class: bool = True,
        geometry: Geometry = "axis_aligned",
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: Literal["botsort"],
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        strong_score: float = 0.6,
        weak_score: float = 0.1,
        new_track_score: float = 0.7,
        min_iou: float = 0.2,
        weak_min_iou: float = 0.5,
        confirm_hits: int = 2,
        max_unseen_s: float = 1.0,
        new_track_max_iou: float = 0.5,
        same_class: bool = True,
        appearance: bool = False,
        appearance_distance: float = 0.25,
        appearance_min_iou: float = 0.5,
        appearance_keep: float = 0.9,
        appearance_refresh_s: float = 1.0,
        geometry: Geometry = "axis_aligned",
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: Literal["tracky"],
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        strong_score: float = 0.6,
        weak_score: float = 0.1,
        new_track_score: float = 0.7,
        min_iou: float = 0.2,
        weak_min_iou: float = 0.5,
        tentative_min_iou: float = 0.3,
        rescue_buffer: float = 0.5,
        confirm_hits: int = 2,
        max_unseen_s: float = 1.5,
        new_track_max_iou: float = 0.5,
        fade_s: float = 0.0,
        fade_to: float = 0.5,
        reentry_unseen_s: float = 8.0,
        reentry_margin: float = 0.0,
        reentry_min_pan: float = 0.35,
        reentry_pan_tau_s: float = 3.0,
        same_class: bool = True,
        appearance: bool = False,
        appearance_distance: float = 0.25,
        appearance_min_iou: float = 0.5,
        appearance_keep: float = 0.9,
        appearance_refresh_s: float = 1.0,
        reid: bool = False,
        reid_min_similarity: float = 0.75,
        geometry: Geometry = "axis_aligned",
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: Literal["bytetrack"],
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        strong_score: float = 0.6,
        weak_score: float = 0.1,
        new_track_score: float | None = None,
        min_iou: float = 0.2,
        weak_min_iou: float = 0.5,
        confirm_hits: int = 2,
        max_unseen_s: float = 1.0,
        new_track_max_iou: float = 0.5,
        same_class: bool = True,
        geometry: Geometry = "axis_aligned",
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: Literal["ocsort"],
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        min_score: float = 0.6,
        min_iou: float = 0.3,
        direction_weight: float = 0.2,
        direction_steps: int = 3,
        direction_min_shift: float = 1.0,
        rescue_buffer: float = 0.5,
        rescue_min_iou: float = 0.2,
        confirm_hits: int = 2,
        max_unseen_s: float = 1.0,
        new_track_max_iou: float = 0.5,
        same_class: bool = True,
        geometry: Geometry = "axis_aligned",
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: Literal["deepocsort"],
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        min_score: float = 0.6,
        min_iou: float = 0.3,
        direction_weight: float = 0.2,
        direction_steps: int = 3,
        direction_min_shift: float = 1.0,
        appearance_weight: float = 0.75,
        appearance_boost: float = 0.5,
        appearance_keep: float = 0.95,
        appearance_refresh_s: float = 1.0,
        rescue_buffer: float = 0.5,
        rescue_min_iou: float = 0.2,
        confirm_hits: int = 2,
        max_unseen_s: float = 1.0,
        new_track_max_iou: float = 0.5,
        same_class: bool = True,
        geometry: Geometry = "axis_aligned",
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: Literal["hybridsort"],
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        strong_score: float = 0.6,
        weak_score: float = 0.1,
        new_track_score: float = 0.7,
        min_iou: float = 0.3,
        weak_min_iou: float = 0.5,
        confirm_hits: int = 2,
        max_unseen_s: float = 1.0,
        new_track_max_iou: float = 0.5,
        direction_weight: float = 0.2,
        direction_steps: int = 3,
        confidence_weight: float = 0.2,
        rescue_buffer: float = 0.5,
        rescue_min_iou: float = 0.2,
        same_class: bool = True,
        appearance: bool = False,
        appearance_weight: float = 0.75,
        appearance_boost: float = 0.5,
        appearance_keep: float = 0.95,
        appearance_refresh_s: float = 1.0,
        geometry: Geometry = "axis_aligned",
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: Literal["boosttrack"],
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        strong_score: float = 0.6,
        weak_score: float = 0.1,
        new_track_score: float = 0.7,
        min_iou: float = 0.25,
        buffer: float = 0.15,
        confirm_hits: int = 3,
        max_unseen_s: float = 1.0,
        shape_weight: float = 0.25,
        mahalanobis_weight: float = 0.25,
        same_class: bool = True,
        appearance: bool = False,
        appearance_weight: float = 0.75,
        appearance_boost: float = 0.5,
        appearance_keep: float = 0.95,
        appearance_refresh_s: float = 1.0,
        geometry: Geometry = "axis_aligned",
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: Literal["tracktrack"],
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        strong_score: float = 0.6,
        weak_score: float = 0.1,
        new_track_score: float = 0.7,
        min_iou: float = 0.2,
        confirm_hits: int = 2,
        max_unseen_s: float = 1.0,
        new_track_max_iou: float = 0.5,
        same_class: bool = True,
        appearance: bool = False,
        appearance_distance: float = 0.25,
        appearance_min_iou: float = 0.5,
        appearance_keep: float = 0.9,
        appearance_refresh_s: float = 1.0,
        geometry: Geometry = "axis_aligned",
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: Literal["cbiou"],
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        min_score: float = 0.6,
        buffers: tuple[float, float] = (0.3, 0.5),
        min_iou: float = 0.3,
        motion_steps: int = 5,
        confirm_hits: int = 1,
        max_unseen_s: float = 1.0,
        same_class: bool = True,
        geometry: Geometry = "axis_aligned",
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: Literal["sfsort"],
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        strong_score: float = 0.82,
        weak_score: float = 0.3,
        new_track_score: float = 0.7,
        min_similarity: float = 0.5,
        min_iou: float = 0.9,
        adapt_to_crowd: bool = True,
        confirm_hits: int = 1,
        max_unseen_s: float = 1.0,
        edge_margin: float = 0.1,
        edge_unseen_s: float = 0.7,
        same_class: bool = True,
        geometry: Geometry = "axis_aligned",
    ) -> None: ...

    # A Config, or a name only known at run time. No options: with `**options`
    # here a misspelt option would pass the type check through this overload.
    @overload
    def __init__(
        self,
        config: Config | str,
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
    ) -> None: ...

    def __init__(
        self,
        config: Config | str,
        *,
        fps: float | None = None,
        invalid: Invalid = "raise",
        on_bad_time: OnBadTime = "raise",
        include: Include = (),
        image_size: tuple[float, float] | None = None,
        **options: Any,
    ) -> None:
        """Compile the config into a native engine."""
        preset: str | None = None
        preset_options: dict[str, Any] | None = None
        if isinstance(config, str):
            preset = config
            preset_options = dict(options)
            config = _from_preset(config, options)
        elif not isinstance(cast(object, config), Config):
            raise ConfigError(f"config must be a Config or a preset name, got {config!r}")
        elif options:
            raise ConfigError(
                f"option {next(iter(options))!r} needs a preset name. "
                "To change a Config, use dataclasses.replace"
            )
        if fps is not None:
            fps = _number("fps", fps, 0.0)
            if fps == 0:
                raise ConfigError("fps must be above 0, got 0")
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
        if image_size is not None:
            image_size = _image_size(image_size)
        elif config.lifecycle.edge_margin > 0:
            raise ConfigError(
                f"edge_margin ({config.lifecycle.edge_margin}) needs the size of the frames. "
                "Pass image_size=(width, height) to Tracker, or set edge_margin=0 (a preset "
                "option, or Lifecycle.edge_margin) to treat lost tracks alike everywhere"
            )
        self._config = config
        self._uses_appearance = uses_appearance(config)
        self._image_size = image_size
        self._preset = preset
        self._preset_options = preset_options
        self._fps = fps
        self._invalid = invalid
        self._on_bad_time = on_bad_time
        self._include = tuple(s for s in _STATE_BITS if s in states)
        from tracky import _state  # noqa: PLC0415 (not needed until a tracker is made)

        meta = (
            b""
            if uses_custom(config)
            else _state.encode_metadata(
                config,
                fps=fps,
                invalid=invalid,
                on_bad_time=on_bad_time,
                include=self._include,
                image_size=image_size,
                preset=preset,
                preset_options=preset_options,
            )
        )
        self._engine = _compile(
            config, self._include, invalid, on_bad_time, fps, image_size=image_size, meta=meta
        )

    @property
    def config(self) -> Config:
        """The config in use, with every value resolved."""
        return self._config

    @property
    def stats(self) -> Stats:
        """Counts since the tracker was created."""
        return Stats(*self._engine.stats())

    def update(
        self,
        dets: npt.ArrayLike | None = None,
        timestamp: float | None = None,
        *,
        boxes: npt.ArrayLike | None = None,
        scores: npt.ArrayLike | None = None,
        class_ids: npt.ArrayLike | None = None,
        camera: npt.ArrayLike | None = None,
        embeddings: npt.ArrayLike | None = None,
        image: object = None,
        embedder: Callable[[object, npt.NDArray[np.float32]], npt.ArrayLike] | None = None,
    ) -> Tracks:
        """Track one frame.

        Pass either ``dets`` or ``boxes`` and ``scores``. A contiguous ``float32``
        array is the fast path; other number types and layouts are converted. The
        input is not modified.

        Input arrays must not be written to until this call returns. Rust reads them
        while the frame runs, including without the interpreter lock.

        With ``fps``, the frame's time is ``frame_index / fps``. The index starts at
        0 and advances each time this returns. A call that raises does not count,
        so after skipping a bad frame, pass an empty one in its place.

        Args:
            dets: ``[N, 6]`` for an axis-aligned tracker: x1, y1, x2, y2 (pixels),
                score (0 to 1), class (a whole number). For an oriented tracker,
                ``[N, 7]``: cx, cy, w, h, angle (radians), score, class.
            timestamp: seconds, later than the previous frame's. Required without
                ``fps``, not allowed with it.
            boxes: instead of ``dets``: ``[N, 4]`` axis-aligned x1, y1, x2, y2, or
                ``[N, 5]`` oriented cx, cy, w, h, angle.
            scores: ``[N]``, 0 to 1.
            class_ids: ``[N]``, whole numbers. 0 if not given.
            camera: the ``[2, 3]`` matrix ``[[a, b, tx], [c, d, ty]]`` from the frame
                of the previous call to this one, in pixels. A point ``(x, y)`` of the
                previous frame is at ``(a x + b y + tx, c x + d y + ty)`` in this one,
                so a pan has ``tx`` and ``ty``, a zoom has ``a`` and ``d``, and a turn
                has ``b`` and ``c``. Tracks are moved by it before they are predicted.
                ``None``, the default, means the camera did not move. Nothing is
                computed for it then. Any array of numbers works. The ``botsort`` preset
                is built for moving cameras. The matrix of a skipped frame is kept for
                the next one.
            embeddings: ``[N, D]``, one row for each detection, in the same order. A
                configuration that uses appearance needs it in every call with
                detections, and one that does not use it refuses it. Each row is scaled to
                length 1; a row of zeros means no embedding for that detection, and only
                strong detections are read. ``D`` is from 1 to 8192 and stays the same
                until `reset`. A frame without detections takes ``[0, D]`` or an empty
                list. Any array of numbers works; a contiguous ``float32`` array is the
                fast path. Cannot be combined with ``image`` and ``embedder``.
            image: the frame handed to ``embedder`` unchanged. Required with
                ``embedder``, and not allowed without it.
            embedder: ``embedder(image, boxes)``, called with the boxes
                ``[K, 4]`` (float32, x1, y1, x2, y2) of only the detections a selective
                ReID needs, and returning ``[K, D]`` embeddings. When given, the existing
                embeddings path is not used. Requires ``image``, and the tracker must use
                appearance.

        Raises:
            ValueError: bad input or a bad time. Nothing changes then.
        """
        _check_embedding_inputs(embeddings, image, embedder, self._uses_appearance)
        matrix = None if camera is None else _camera(camera)
        rounded = None
        width = 7 if self._config.geometry == "oriented" else 6
        if (
            type(dets) is np.ndarray
            and dets.dtype is _FLOAT32
            and dets.ndim == 2
            and dets.shape[1] == width
            and dets.flags.aligned
            and boxes is None
            and scores is None
            and class_ids is None
        ):
            array = dets
        else:
            array, rounded = _convert(dets, boxes, scores, class_ids, self._config.geometry)
        # A missing embedding is reported by the engine, after the detections are checked.
        vectors = None if embeddings is None else _embeddings(embeddings, len(array))
        # Check the timestamp before the engine call, so only its own overflow is
        # reported as a bad timestamp and callback errors reach the caller unchanged.
        # A wrong type is left to the engine, which reports it as before.
        if timestamp is not None:
            try:
                math.isfinite(timestamp)
            except OverflowError:
                raise ValueError(
                    "timestamp must be finite, got a number too large for that"
                ) from None
        try:
            # The calls without embeddings are as before, so they cost no more.
            if embedder is not None:
                return Tracks(
                    self._engine.update_with_embedder(array, timestamp, matrix, image, embedder)
                )
            if vectors is not None:
                return Tracks(self._engine.update(array, timestamp, matrix, vectors))
            if matrix is None:
                return Tracks(self._engine.update(array, timestamp))
            return Tracks(self._engine.update(array, timestamp, matrix))
        except ValueError as error:
            # The engine saw NaN for a class that float32 would have rounded.
            if rounded is None or not str(error).startswith(f"dets[{rounded[0]}] "):
                raise
            raise ValueError(
                f"dets[{rounded[0]}] has class {rounded[1]!r}, which is not a whole number of "
                "at most 16777216. Use Tracker(..., invalid='drop') to ignore such boxes"
            ) from None

    def update_from(
        self,
        result: object,
        timestamp: float | None = None,
        *,
        camera: npt.ArrayLike | None = None,
        embeddings: npt.ArrayLike | None = None,
        image: object = None,
        embedder: Callable[[object, npt.NDArray[np.float32]], npt.ArrayLike] | None = None,
    ) -> Tracks:
        """Track one frame from a detector's result.

        Converts ``result`` with `tracky.adapters.detections` using this tracker's
        geometry, then calls `update`. See `tracky.adapters.detections` for the
        supported results.
        """
        from tracky.adapters import detections  # noqa: PLC0415 (keeps import tracky light)

        return self.update(
            detections(result, geometry=self._config.geometry),
            timestamp,
            camera=camera,
            embeddings=embeddings,
            image=image,
            embedder=embedder,
        )

    def reset(self) -> None:
        """Forget all tracks and the time, for a new video. Ids and stats continue."""
        self._engine.reset()

    def to_state(self) -> bytes:
        """Capture the tracker's config, options and live state as bytes.

        `Tracker.from_state` restores a tracker whose later `update` calls give
        bit-identical results.
        """
        if uses_custom(self._config):
            raise ConfigError("Config with Custom(...) cannot be saved to dict/TOML/JSON")
        from tracky import _state  # noqa: PLC0415

        meta, state = self._engine._save_state()
        return _state.encode(meta, state)

    @classmethod
    def from_state(cls, data: bytes | bytearray | memoryview) -> Self:
        """Restore a tracker saved by `to_state` or `save_state`."""
        from tracky import _state  # noqa: PLC0415

        meta, state = _state.decode(data)
        info = _state.decode_metadata(meta)
        tracker = cls.__new__(cls)
        tracker._config = info.config
        tracker._uses_appearance = uses_appearance(info.config)
        tracker._image_size = info.image_size
        tracker._preset = info.preset
        tracker._preset_options = info.preset_options
        tracker._fps = info.fps
        tracker._invalid = info.invalid
        tracker._on_bad_time = info.on_bad_time
        tracker._include = info.include
        tracker._engine = _compile(
            info.config,
            info.include,
            info.invalid,
            info.on_bad_time,
            info.fps,
            image_size=info.image_size,
            meta=meta,
        )
        tracker._engine._restore_state(state)
        return tracker

    def save_state(self, path: str | os.PathLike[str]) -> None:
        """Write `to_state` to ``path``."""
        from pathlib import Path  # noqa: PLC0415 (not needed to track)

        Path(path).write_bytes(self.to_state())

    @classmethod
    def load_state(cls, path: str | os.PathLike[str]) -> Self:
        """Read a tracker saved by `save_state`."""
        from pathlib import Path  # noqa: PLC0415

        return cls.from_state(Path(path).read_bytes())

    def explain(self) -> str:
        """The whole pipeline as text, marking what differs from the preset."""
        from tracky._explain import explain  # noqa: PLC0415 (not needed to track)

        time = "timestamp on every call" if self._fps is None else f"fps = {self._fps}"
        options = {
            "time": time,
            "invalid": self._invalid,
            "on_bad_time": self._on_bad_time,
            "include": ", ".join(self._include) or "none",
        }
        if self._image_size is not None:
            options["image_size"] = ", ".join(map(repr, self._image_size))
        text = explain(self._config, self._preset, options)
        if self._config.lifecycle.reentry_unseen_s > 0:
            if self._image_size is None:
                text += "\n\nborder re-entry: off (pass image_size to enable)"
            else:
                text += "\n\nborder re-entry: acts only with camera= in update"
        return text

    def reconfigure(  # noqa: PLR0912, PLR0915
        self,
        config: Config | str | None = None,
        *,
        fps: float | None | object = _UNSET,  # noqa: RUF036
        invalid: Invalid | object = _UNSET,
        on_bad_time: OnBadTime | object = _UNSET,
        include: Include | object = _UNSET,
        image_size: tuple[float, float] | None | object = _UNSET,  # noqa: RUF036
        **options: Any,  # noqa: ANN401
    ) -> None:
        """Change the config or tracker options between frames, keeping the tracks.

        Args:
            config: a new `Config`, a preset name, or ``None`` to keep the current config
                and change its options.
            fps: cannot be changed; passed at all it raises `ConfigError`.
            invalid: ``"raise"`` or ``"drop"``, as in `Tracker`.
            on_bad_time: ``"raise"`` or ``"skip"``, as in `Tracker`.
            include: states returned besides confirmed, as in `Tracker`.
            image_size: ``(width, height)`` or ``None`` to clear it.
            **options: preset options, merged with those given before when the tracker
                was built from a preset.

        Raises:
            ConfigError: an unknown preset or option, an invalid value, or a change that
                needs a new tracker (a new motion model, replay while tracks exist, a
                capacity below the live track count, or a larger history after
                observations were evicted).
        """
        if fps is not _UNSET:
            raise ConfigError("fps cannot be changed by reconfigure(); create a new Tracker")
        if (
            config is None
            and invalid is _UNSET
            and on_bad_time is _UNSET
            and include is _UNSET
            and image_size is _UNSET
            and not options
        ):
            return
        new_config: Config
        new_preset: str | None
        new_preset_options: dict[str, Any] | None
        if isinstance(config, Config):
            if options:
                raise ConfigError(
                    f"option {next(iter(options))!r} needs a preset name. "
                    "To change a Config, use dataclasses.replace"
                )
            new_config = config
            new_preset = None
            new_preset_options = None
        elif isinstance(config, str):
            new_config = _from_preset(config, options)
            new_preset = config
            new_preset_options = dict(options)
        elif config is None:
            if options:
                if self._preset is None:
                    raise ConfigError(
                        "preset options need a tracker created from a preset name. "
                        "Pass a new Config, for example dataclasses.replace(tracker.config, ...)"
                    )
                new_preset = self._preset
                new_preset_options = {**(self._preset_options or {}), **options}
                new_config = _from_preset(new_preset, new_preset_options)
            else:
                new_config = self._config
                new_preset = self._preset
                new_preset_options = self._preset_options
        else:
            raise ConfigError(f"config must be a Config, a preset name or None, got {config!r}")
        if invalid is _UNSET:
            new_invalid: Invalid = self._invalid
        else:
            if invalid not in ("raise", "drop"):
                raise ConfigError(f"invalid must be 'raise' or 'drop', got {invalid!r}")
            new_invalid = invalid
        if on_bad_time is _UNSET:
            new_on_bad_time: OnBadTime = self._on_bad_time
        else:
            if on_bad_time not in ("raise", "skip"):
                raise ConfigError(f"on_bad_time must be 'raise' or 'skip', got {on_bad_time!r}")
            new_on_bad_time = on_bad_time
        if include is _UNSET:
            new_include = self._include
        else:
            given = cast("Include | str", include)
            states = (given,) if isinstance(given, str) else tuple(given)
            if isinstance(given, str) or any(s not in ("tentative", "lost") for s in states):
                raise ConfigError(
                    "include must hold only 'tentative' and 'lost' (confirmed tracks are "
                    f"always returned), got {include!r}"
                )
            new_include = tuple(s for s in _STATE_BITS if s in states)
        if image_size is _UNSET:
            new_image_size = self._image_size
        elif image_size is None:
            new_image_size = None
        else:
            new_image_size = _image_size(image_size)
        if new_image_size is None and new_config.lifecycle.edge_margin > 0:
            raise ConfigError(
                f"edge_margin ({new_config.lifecycle.edge_margin}) needs the size of the frames. "
                "Pass image_size=(width, height) to Tracker, or set edge_margin=0 (a preset "
                "option, or Lifecycle.edge_margin) to treat lost tracks alike everywhere"
            )
        new_uses_appearance = uses_appearance(new_config)
        from tracky import _state  # noqa: PLC0415 (not needed until a tracker is made)

        meta = (
            b""
            if uses_custom(new_config)
            else _state.encode_metadata(
                new_config,
                fps=self._fps,
                invalid=new_invalid,
                on_bad_time=new_on_bad_time,
                include=new_include,
                image_size=new_image_size,
                preset=new_preset,
                preset_options=new_preset_options,
            )
        )
        arguments = _engine_arguments(
            new_config,
            new_include,
            new_invalid,
            new_on_bad_time,
            image_size=new_image_size,
            meta=meta,
        )
        try:
            self._engine._reconfigure(**arguments)
        except ValueError as error:
            raise ConfigError(str(error)) from None
        self._config = new_config
        self._uses_appearance = new_uses_appearance
        self._image_size = new_image_size
        self._preset = new_preset
        self._preset_options = new_preset_options
        self._invalid = new_invalid
        self._on_bad_time = new_on_bad_time
        self._include = new_include


def _check_embedding_inputs(
    embeddings: npt.ArrayLike | None,
    image: object,
    embedder: Callable[[object, npt.NDArray[np.float32]], npt.ArrayLike] | None,
    uses_appearance: bool,
) -> None:
    """Check embeddings, image and embedder together before a frame is sent."""
    if embeddings is not None and embedder is not None:
        raise ValueError("pass either embeddings= or embedder=, not both")
    if image is not None and embedder is None:
        raise ValueError("image= needs embedder=; pass both together")
    if embedder is not None:
        if image is None:
            raise ValueError("embedder= needs image=; pass both together")
        if not callable(embedder):
            raise ValueError(f"embedder must be callable, got {embedder!r}")
        if not uses_appearance:
            raise ValueError(
                "an embedder was given, but this tracker does not use appearance. Leave "
                "it out, or use botsort(appearance=True), deepocsort, tracky(reid=True), an "
                "Appearance similarity, or an AppearanceFloor or AppearanceBonus in a "
                "Match.prefer"
            )
    elif embeddings is not None and not uses_appearance:
        raise ValueError(
            "embeddings were given, but this tracker does not use appearance. Leave them "
            "out, or use botsort(appearance=True), deepocsort, tracky(reid=True), an "
            "Appearance similarity, or an AppearanceFloor or AppearanceBonus in a "
            "Match.prefer"
        )


def _from_preset(name: str, options: dict[str, Any]) -> Config:
    preset = PRESETS.get(name)
    if preset is None:
        raise ConfigError(f"unknown preset {name!r}. Allowed: {', '.join(PRESETS)}")
    allowed = preset.__kwdefaults__ or {}
    for option in options:
        if option not in allowed:
            raise ConfigError(
                f"unknown option {option!r} for preset {name!r}. Allowed: {', '.join(allowed)}"
            )
    return preset(**options)


def _image_size(value: object) -> tuple[float, float]:
    sizes = _sequence("image_size", value)
    if len(sizes) != 2:
        raise ConfigError(f"image_size must be (width, height), got {value!r}")
    width, height = (_number("image_size", size, 0.0) for size in sizes)
    if not width or not height:
        raise ConfigError(f"image_size must be above 0, got {value!r}")
    return width, height


def _motion(config: Config) -> tuple[int, list[float]]:
    """The engine's kind of motion model and its values."""
    motion = config.motion
    if isinstance(motion, ConstantVelocity):
        return 0, [
            motion.position_noise,
            motion.velocity_noise,
            motion.detection_noise,
            motion.start_position_noise,
            motion.start_velocity_noise,
            float(motion.noise_by_score),
            motion.noise_score_scale,
            motion.noise_score_floor,
            float(motion.freeze_lost_size),
        ]
    if isinstance(motion, AverageVelocity):
        return 1, [float(motion.steps)]
    return 2, []


def _class_override(
    class_id: int, override: ClassOverride
) -> tuple[
    int,
    float | None,
    float | None,
    float | None,
    int | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
]:
    """An override as the engine's 10-tuple."""
    return (
        class_id,
        override.strong_score,
        override.weak_score,
        override.new_track_score,
        override.confirm_hits,
        override.max_unseen_s,
        override.edge_unseen_s,
        override.fade_s,
        override.fade_to,
        override.new_track_max_iou,
    )


def _engine_arguments(
    config: Config,
    include: tuple[str, ...],
    invalid: str,
    on_bad_time: str,
    *,
    image_size: tuple[float, float] | None,
    meta: bytes,
) -> dict[str, Any]:
    stages = []
    custom: list[Callable[..., Any]] = []
    for stage in config.stages:
        terms = getattr(stage.similarity, "terms", (stage.similarity,))
        encoded: list[tuple[int, float]] = []
        for term in terms:
            if isinstance(term, Custom):
                encoded.append((_CUSTOM_TERM, float(len(custom))))
                custom.append(term.fn)
            elif isinstance(term, IoU) and term.track_box == "last_seen":
                encoded.append((_LAST_SEEN_IOU, term.buffer))
            else:
                encoded.append((_TERM_KINDS[type(term).__name__], getattr(term, "buffer", 0.0)))
        stages.append(
            (
                _DETECTION_BITS[stage.dets],
                sum(_STATE_BITS[s] for s in stage.tracks),
                encoded,
                min(stage.min_similarity, _HIGHEST_MIN_SIMILARITY),
                stage.min_similarity_per_tenfold,
                [_preference(p) for p in stage.prefer],
            )
        )
    assert config.scores.new_track is not None
    arguments: dict[str, Any] = {
        "strong": config.scores.strong,
        "weak": config.scores.weak,
        "new_track": config.scores.new_track,
        "strong_per_tenfold": config.scores.strong_per_tenfold,
        "new_track_per_tenfold": config.scores.new_track_per_tenfold,
        "geometry": 0 if config.geometry == "axis_aligned" else 1,
        "motion": _motion(config),
        "replay_gaps": isinstance(config.motion, ConstantVelocity) and config.motion.replay_gaps,
        "stages": stages,
        "confirm_hits": config.lifecycle.confirm_hits,
        "max_unseen_s": config.lifecycle.max_unseen_s,
        "new_track_max_iou": config.lifecycle.new_track_max_iou,
        "max_tracks": config.lifecycle.max_tracks,
        "same_class": config.same_class,
        "include": sum(_STATE_BITS[s] for s in include),
        "drop_invalid": invalid == "drop",
        "skip_bad_time": on_bad_time == "skip",
        "edge_margin": config.lifecycle.edge_margin,
        "edge_unseen_s": config.lifecycle.edge_unseen_s,
        "fade_s": config.lifecycle.fade_s,
        "fade_to": config.lifecycle.fade_to,
        "reentry_unseen_s": config.lifecycle.reentry_unseen_s,
        "reentry_margin": config.lifecycle.reentry_margin,
        "reentry_min_pan": config.lifecycle.reentry_min_pan,
        "reentry_pan_tau_s": config.lifecycle.reentry_pan_tau_s,
        "image_size": image_size,
        "appearance": (
            (config.appearance.keep, config.appearance.by_score, config.appearance.refresh_s)
            if uses_appearance(config)
            else None
        ),
        "per_class": [
            _class_override(class_id, override)
            for class_id, override in cast(
                "tuple[tuple[int, ClassOverride], ...]", config.per_class
            )
        ],
        "class_groups": [list(group) for group in config.class_groups],
        "meta": meta,
    }
    if custom:
        arguments["custom"] = custom
    return arguments


def _compile(
    config: Config,
    include: tuple[str, ...],
    invalid: str,
    on_bad_time: str,
    fps: float | None,
    *,
    image_size: tuple[float, float] | None,
    meta: bytes,
) -> "_core._Engine":
    arguments = _engine_arguments(
        config,
        include,
        invalid,
        on_bad_time,
        image_size=image_size,
        meta=meta,
    )
    arguments["fps"] = fps
    return _core._Engine(**arguments)


def _preference(
    preference: Direction | Confidence | Shape | Mahalanobis | AppearanceFloor | AppearanceBonus,
) -> tuple[int, float, float, float]:
    """A preference as the engine's ``(kind, a, b, c)``."""
    if isinstance(preference, Direction):
        return (0, preference.per_radian, float(preference.steps), preference.min_shift)
    if isinstance(preference, Confidence):
        return (3, preference.weight, 0.0, 0.0)
    if isinstance(preference, Shape):
        return (4, preference.weight, 0.0, 0.0)
    if isinstance(preference, Mahalanobis):
        return (5, preference.weight, 0.0, 0.0)
    if isinstance(preference, AppearanceFloor):
        return (1, preference.max_distance, preference.min_iou, 0.0)
    return (2, preference.weight, preference.boost, 0.0)


def _embeddings(value: npt.ArrayLike, rows: int) -> npt.NDArray[np.float32] | None:
    """``embeddings`` as contiguous float32 ``[rows, D]``, or None for an empty list.

    An empty list is allowed only without detections. The engine checks the values.
    """
    array = _numbers("embeddings", value)
    if array.shape == (0,) and rows == 0:
        return None
    if array.ndim != 2 or array.shape[0] != rows:
        raise ValueError(
            f"embeddings must be [N, D] with one row per detection, N = {rows}, got shape "
            f"{array.shape}"
        )
    if not 1 <= array.shape[1] <= _MOST_EMBEDDING_WIDTH:
        raise ValueError(
            f"embeddings must have between 1 and {_MOST_EMBEDDING_WIDTH} numbers per row, "
            f"got {array.shape[1]}"
        )
    # A value too large for float32 becomes infinite, which the engine rejects.
    with np.errstate(over="ignore"):
        return np.ascontiguousarray(array, dtype=np.float32)


def _camera(value: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """The camera matrix as float64. The engine checks its shape and values."""
    try:
        array = np.asarray(value)
    except ValueError as error:  # ragged, such as [[1, 0, 0], [0, 1]]
        raise ValueError(f"camera must be a [2, 3] array of numbers, got {value!r}") from error
    if array.dtype.kind not in "fiu":
        raise ValueError(
            f"camera must hold numbers, got dtype {array.dtype}. "
            "Pass a [2, 3] array such as [[a, b, tx], [c, d, ty]]"
        )
    return np.asarray(array, dtype=np.float64)


def _numbers(name: str, value: npt.ArrayLike) -> npt.NDArray[Any]:
    try:
        array = np.asarray(value)
    except ValueError as error:  # ragged, such as [[1, 2], [1]]
        raise ValueError(
            f"{name} must be an array with the same number of values in every row, got {value!r}"
        ) from error
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must hold numbers, got dtype {array.dtype}")
    return array


def _shaped(name: str, value: npt.ArrayLike, columns: int) -> npt.NDArray[Any]:
    """``[N, columns]``; an empty 1D input such as ``[]`` counts as no rows."""
    array = _numbers(name, value)
    if array.shape == (0,):
        return array.reshape(0, columns)
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError(f"{name} must have shape [N, {columns}], got {array.shape}")
    return array


def _column(name: str, value: npt.ArrayLike, rows: int) -> npt.NDArray[Any]:
    array = _numbers(name, value)
    if array.shape != (rows,):
        raise ValueError(f"{name} must have shape [{rows}], one per box, got {array.shape}")
    return array


def _convert(
    dets: npt.ArrayLike | None,
    boxes: npt.ArrayLike | None,
    scores: npt.ArrayLike | None,
    class_ids: npt.ArrayLike | None,
    geometry: Geometry = "axis_aligned",
) -> tuple[npt.NDArray[np.float32], tuple[int, float] | None]:
    """The input as ``[N, 6]`` or ``[N, 7]`` float32, by the box geometry.

    A class that float32 would round is never a valid one, but could round to one,
    so it becomes NaN and the engine rejects or drops it. The second result is then
    the first such row and its class.
    """
    width = 7 if geometry == "oriented" else 6
    box_columns = width - 2
    class_column = width - 1
    # Too large for float32 becomes infinite, which the engine rejects.
    with np.errstate(over="ignore"):
        if dets is not None:
            if boxes is not None or scores is not None or class_ids is not None:
                raise ValueError("pass either dets or boxes=, scores= and class_ids=, not both")
            given = _shaped("dets", dets, width)
            classes = given[:, class_column]
            array = np.asarray(given, dtype=np.float32)
        else:
            if boxes is None or scores is None:
                raise ValueError("update() needs dets, or boxes= and scores=")
            corners = _shaped("boxes", boxes, box_columns)
            rows = len(corners)
            array = np.zeros((rows, width), dtype=np.float32)
            array[:, :box_columns] = corners
            array[:, width - 2] = _column("scores", scores, rows)
            classes = array[:, class_column]
            if class_ids is not None:
                classes = _column("class_ids", class_ids, rows)
                array[:, class_column] = classes
    changed = (array[:, class_column] != classes) & ~np.isnan(array[:, class_column])
    if not changed.any():
        return array, None
    # A float32 input cannot get here, so this never writes to the caller's array.
    row = int(changed.argmax())
    value = classes[row].item()
    array[changed, class_column] = np.nan
    return array, (row, value)
