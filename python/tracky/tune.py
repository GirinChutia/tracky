"""Config tuning: search any config field for accuracy against speed.

The tuner composes `tracky.cache.SequenceCache`, `tracky.eval.evaluate_sequences`,
`tracky.Tracker` and `tracky.Config`. Every candidate is applied through
`apply_overrides`, which converts the config to a plain dict, sets the dotted
field path and rebuilds it with `Config.from_dict`. The best config is therefore
an ordinary `Config` that saves and loads like any other.

Invalid candidates (for example ``scores.weak`` above ``scores.strong``) are
skipped during the search; if no candidate is valid the whole run raises
`ValueError`. ``trials`` is the number of candidates drawn for a random search,
so a skipped candidate does not cause another draw.
"""

from __future__ import annotations

import itertools
import math
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np

from tracky.cache import SequenceCache
from tracky.config import Config, ConfigError
from tracky.eval import EvalResult, evaluate_sequences
from tracky.presets import PRESETS
from tracky.tracker import Tracker

__all__ = [
    "Choice",
    "FloatRange",
    "IntRange",
    "Trial",
    "TuneResult",
    "apply_overrides",
    "tune",
]

Invalid = Literal["raise", "drop"]
OnBadTime = Literal["raise", "skip"]
Metric = Literal["hota", "mota", "idf1", "deta", "assa"]

_METRICS: tuple[str, ...] = ("hota", "mota", "idf1", "deta", "assa")
_CLASS_OVERRIDE_FIELDS: tuple[str, ...] = (
    "strong_score",
    "weak_score",
    "new_track_score",
    "confirm_hits",
    "max_unseen_s",
    "edge_unseen_s",
    "fade_s",
    "fade_to",
    "new_track_max_iou",
)
_INDEX_PATTERN = re.compile(r"-?[0-9]+")


def _finite_number(name: str, value: object) -> float:
    """Return ``value`` as a finite float."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _whole_number(name: str, value: object) -> int:
    """Return ``value`` as an int."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    return int(value)


@dataclass(frozen=True, slots=True)
class Choice:
    """Discrete candidate values for one config field.

    The values are stored as a tuple. They must be non-empty.
    """

    values: Sequence[Any]
    """The candidate values, at least one."""

    def __post_init__(self) -> None:
        """Check that there is at least one candidate value."""
        if isinstance(self.values, str | bytes) or not isinstance(self.values, Sequence):
            raise ValueError(
                f"Choice.values must be a sequence of candidate values, got {self.values!r}"
            )
        if not self.values:
            raise ValueError("Choice.values must not be empty")
        object.__setattr__(self, "values", tuple(self.values))


@dataclass(frozen=True, slots=True)
class FloatRange:
    """A continuous float range for one config field.

    The search draws uniformly between ``low`` and ``high``, or uniformly in
    log space when ``log`` is true.
    """

    low: float
    """The lower bound, included."""
    high: float
    """The upper bound, included, and above ``low``."""
    log: bool = field(default=False, kw_only=True)
    """Sample evenly across orders of magnitude. Needs ``low`` above 0."""

    def __post_init__(self) -> None:
        """Check the bounds."""
        low = _finite_number("FloatRange.low", self.low)
        high = _finite_number("FloatRange.high", self.high)
        if low >= high:
            raise ValueError(f"FloatRange.low must be below FloatRange.high, got {low} and {high}")
        if not isinstance(self.log, bool):
            raise ValueError(f"FloatRange.log must be True or False, got {self.log!r}")
        if self.log and low <= 0.0:
            raise ValueError(f"FloatRange.low must be above 0 when log=True, got {low}")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)


@dataclass(frozen=True, slots=True)
class IntRange:
    """An inclusive integer range for one config field.

    It is a discrete search space: the grid holds every value from ``low`` to
    ``high`` in steps of ``step``.
    """

    low: int
    """The lowest value, included."""
    high: int
    """The highest value, included."""
    step: int = field(default=1, kw_only=True)
    """The gap between candidate values, at least 1."""

    def __post_init__(self) -> None:
        """Check the bounds and step."""
        low = _whole_number("IntRange.low", self.low)
        high = _whole_number("IntRange.high", self.high)
        step = _whole_number("IntRange.step", self.step)
        if low > high:
            raise ValueError(f"IntRange.low must not be above IntRange.high, got {low} and {high}")
        if step < 1:
            raise ValueError(f"IntRange.step must be at least 1, got {step}")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)
        object.__setattr__(self, "step", step)

    def values(self) -> tuple[int, ...]:
        """Every candidate value, in ascending order."""
        return tuple(range(self.low, self.high + 1, self.step))


@dataclass(frozen=True, slots=True)
class Trial:
    """One evaluated candidate config."""

    params: dict[str, Any]
    """The field values that were applied, keyed by dotted path."""
    config: Config
    """The rebuilt config for this trial."""
    metrics: EvalResult
    """The evaluation of this trial over all sequences."""
    ms_per_frame: float
    """Milliseconds of tracking time per frame, averaged over all sequences."""
    objective: float
    """The selected metric's value for this trial."""


@dataclass(frozen=True, slots=True)
class TuneResult:
    """The outcome of a `tune` run."""

    best: Trial
    """The trial `tune` selected, within the speed budget if one was given."""
    trials: tuple[Trial, ...]
    """Every valid trial ran, in search order."""
    pareto: tuple[Trial, ...]
    """The non-dominated trials, sorted by ascending ``ms_per_frame``."""
    metric: str
    """The metric that was maximized."""

    @property
    def config(self) -> Config:
        """The config of the best trial."""
        return self.best.config

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write `best`'s config to a ``.toml`` or ``.json`` file."""
        self.best.config.save(path)


def _parse_path(path: object) -> tuple[str | int, ...]:
    """Split a dotted field path into mapping keys and list indexes."""
    if not isinstance(path, str):
        raise ConfigError(f"field path must be a string, got {path!r}")
    if not path:
        raise ConfigError("field path must not be empty")
    tokens: list[str | int] = []
    index = 0
    length = len(path)
    while index < length:
        start = index
        while index < length and path[index] not in ".[]":
            index += 1
        if index == start:
            raise ConfigError(f"invalid field path {path!r} at position {index}")
        tokens.append(path[start:index])
        while index < length and path[index] == "[":
            end = path.find("]", index + 1)
            if end == -1:
                raise ConfigError(f"invalid field path {path!r}: missing ']'")
            raw = path[index + 1 : end]
            if not _INDEX_PATTERN.fullmatch(raw):
                raise ConfigError(
                    f"invalid field path {path!r}: {raw!r} is not a whole-number index"
                )
            tokens.append(int(raw))
            index = end + 1
        if index < length:
            if path[index] != ".":
                raise ConfigError(f"invalid field path {path!r} at position {index}")
            index += 1
            if index == length:
                raise ConfigError(f"invalid field path {path!r}: trailing '.'")
    return tuple(tokens)


def _mapping_key(mapping: Mapping[Any, Any], token: str | int) -> Any:  # noqa: ANN401
    """The key in ``mapping`` that ``token`` refers to."""
    if token in mapping:
        return token
    if isinstance(token, str):
        try:
            number = int(token)
        except ValueError:
            pass
        else:
            if number in mapping:
                return number
        return token
    text = str(token)
    if text in mapping:
        return text
    return token


def _allowed_fields(mapping: Mapping[Any, Any]) -> str:
    names = sorted((str(key) for key in mapping), key=str)
    return ", ".join(names) if names else "nothing"


def _validate_path(data: Mapping[str, Any], path: str) -> None:
    """Check that ``path`` names an existing config field, or a new class override."""
    tokens = _parse_path(path)
    current: Any = data
    for position, token in enumerate(tokens):
        last = position == len(tokens) - 1
        if isinstance(current, Mapping):
            key = _mapping_key(current, token)
            if key in current:
                if last:
                    return
                current = current[key]
                continue
            if tokens[0] == "per_class" and position == 1:
                if last:
                    return
                if len(tokens) == 3 and str(tokens[2]) in _CLASS_OVERRIDE_FIELDS:
                    return
                raise ConfigError(
                    f"{path}: class {token!r} is not in Config.per_class; only one of "
                    f"{', '.join(_CLASS_OVERRIDE_FIELDS)} can be set for a new class"
                )
            if (
                tokens[0] == "per_class"
                and position == 2
                and last
                and str(token) in _CLASS_OVERRIDE_FIELDS
            ):
                return
            raise ConfigError(
                f"{path}: unknown field {token!r}. Allowed: {_allowed_fields(current)}"
            )
        if isinstance(current, list):
            if not isinstance(token, int):
                raise ConfigError(f"{path}: {token!r} is not a list index; use [N]")
            if not -len(current) <= token < len(current):
                raise ConfigError(
                    f"{path}: index {token} is out of range for a list of {len(current)} items"
                )
            if last:
                return
            current = current[token]
            continue
        raise ConfigError(f"{path}: cannot descend into {type(current).__name__} at {token!r}")
    raise ConfigError(f"invalid field path {path!r}")


def _allows_new_key(tokens: tuple[str | int, ...], position: int, token: str | int) -> bool:
    """Whether ``token`` may add a missing key to the mapping at ``position``."""
    if tokens[0] != "per_class":
        return False
    if position == 1 and len(tokens) == 2:
        return True
    return position == 2 and len(tokens) == 3 and str(token) in _CLASS_OVERRIDE_FIELDS


def _set_path(data: dict[str, Any], path: str, value: Any) -> None:  # noqa: ANN401, PLR0912
    """Set ``path`` in the plain dict form of a config."""
    tokens = _parse_path(path)
    current: Any = data
    for position, token in enumerate(tokens):
        last = position == len(tokens) - 1
        if isinstance(current, dict):
            key = _mapping_key(current, token)
            if last:
                if key not in current:
                    if not _allows_new_key(tokens, position, token):
                        raise ConfigError(
                            f"{path}: unknown field {token!r}. Allowed: {_allowed_fields(current)}"
                        )
                    if tokens[0] == "per_class" and position == 1:
                        key = str(token)
                current[key] = value
                return
            if key not in current:
                if tokens[0] == "per_class" and position == 1:
                    key = str(token)
                    current[key] = {}
                else:
                    raise ConfigError(
                        f"{path}: unknown field {token!r}. Allowed: {_allowed_fields(current)}"
                    )
            current = current[key]
            continue
        if isinstance(current, list):
            if not isinstance(token, int):
                raise ConfigError(f"{path}: {token!r} is not a list index; use [N]")
            if not -len(current) <= token < len(current):
                raise ConfigError(
                    f"{path}: index {token} is out of range for a list of {len(current)} items"
                )
            if last:
                current[token] = value
                return
            current = current[token]
            continue
        raise ConfigError(f"{path}: cannot descend into {type(current).__name__} at {token!r}")
    raise ConfigError(f"invalid field path {path!r}")


def apply_overrides(config: Config, params: Mapping[str, Any]) -> Config:
    """Return a new `Config` with ``params`` applied by dotted field path.

    A path walks mappings by key and lists by ``[index]``, for example
    ``scores.strong``, ``stages[0].min_similarity``,
    ``stages[0].similarity[0].buffer``, ``stages[0].prefer[0].weight``,
    ``motion.position_noise``, ``appearance.keep``, ``per_class.2.max_unseen_s``
    or ``per_class[2].max_unseen_s``.

    The change goes through `Config.to_dict` and `Config.from_dict`, so every
    result has passed the strict config validation and saves like any other
    config.

    Args:
        config: the base config.
        params: field paths and their new values.

    Returns:
        The rebuilt config.

    Raises:
        ConfigError: an unknown or malformed path, an invalid value, or an
            invalid combination of values.
    """
    if not isinstance(config, Config):
        raise ConfigError(f"config must be a Config, got {type(config).__name__}")
    if not isinstance(params, Mapping):
        raise ConfigError(f"params must be a mapping, got {type(params).__name__}")
    data = config.to_dict()
    for path, value in params.items():
        if not isinstance(path, str):
            raise ConfigError(f"field path must be a string, got {path!r}")
        _set_path(data, path, value)
    return Config.from_dict(data)


def _normalize_space(
    space: Mapping[str, Choice | FloatRange | IntRange | Sequence[Any]],
) -> dict[str, Choice | FloatRange | IntRange]:
    """Turn plain sequences into `Choice` objects and validate the space."""
    if not isinstance(space, Mapping):
        raise ValueError(f"space must be a mapping, got {type(space).__name__}")
    if not space:
        raise ValueError("space must not be empty")
    normalized: dict[str, Choice | FloatRange | IntRange] = {}
    for name, spec in space.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"space keys must be non-empty strings, got {name!r}")
        if isinstance(spec, Choice | FloatRange | IntRange):
            normalized[name] = spec
        elif isinstance(spec, Sequence) and not isinstance(spec, str | bytes):
            normalized[name] = Choice(spec)
        else:
            raise ValueError(
                f"space[{name!r}] must be a Choice, FloatRange, IntRange or a sequence "
                f"of values, got {type(spec).__name__}"
            )
    return normalized


def _base_config(base: Config | str, preset_options: Mapping[str, Any]) -> Config:
    """Resolve a preset name or config into the base config."""
    if isinstance(base, str):
        preset = PRESETS.get(base)
        if preset is None:
            raise ConfigError(f"unknown preset {base!r}. Allowed: {', '.join(PRESETS)}")
        allowed = preset.__kwdefaults__ or {}
        for option in preset_options:
            if option not in allowed:
                raise ConfigError(
                    f"unknown option {option!r} for preset {base!r}. Allowed: {', '.join(allowed)}"
                )
        return preset(**preset_options)
    if isinstance(base, Config):
        if preset_options:
            raise ConfigError(
                f"option {next(iter(preset_options))!r} needs a preset name. "
                "To change a Config, tune a field through `space`"
            )
        return base
    raise ConfigError(f"base must be a Config or a preset name, got {base!r}")


def _check_fps(fps: object) -> float | None:
    """Validate an explicit fps override."""
    if fps is None:
        return None
    if isinstance(fps, bool) or not isinstance(fps, Real):
        raise ValueError(f"fps must be a number above 0, got {fps!r}")
    number = float(fps)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"fps must be a finite number above 0, got {fps!r}")
    return number


def _check_budget(max_ms_per_frame: object) -> float | None:
    """Validate the optional speed budget."""
    if max_ms_per_frame is None:
        return None
    if isinstance(max_ms_per_frame, bool) or not isinstance(max_ms_per_frame, Real):
        raise ValueError(f"max_ms_per_frame must be a number, got {max_ms_per_frame!r}")
    number = float(max_ms_per_frame)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(
            f"max_ms_per_frame must be finite and at least 0, got {max_ms_per_frame!r}"
        )
    return number


def _check_trials(trials: object) -> int | None:
    """Validate the number of random-search draws."""
    if trials is None:
        return None
    if isinstance(trials, bool) or not isinstance(trials, Integral):
        raise ValueError(f"trials must be a whole number, got {trials!r}")
    count = int(trials)
    if count < 1:
        raise ValueError(f"trials must be at least 1, got {count}")
    return count


def _check_threshold(iou_threshold: object) -> float:
    """Validate the IoU threshold for CLEAR MOT and IDF1."""
    if isinstance(iou_threshold, bool) or not isinstance(iou_threshold, Real):
        raise ValueError(f"iou_threshold must be a number between 0 and 1, got {iou_threshold!r}")
    number = float(iou_threshold)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"iou_threshold must be between 0 and 1, got {iou_threshold!r}")
    return number


def _normalize_sequences(
    sequences: SequenceCache | Sequence[SequenceCache], fps: float | None
) -> tuple[SequenceCache, ...]:
    """Check the cache or caches and their ground truth and timing source."""
    raw: object = sequences
    if isinstance(raw, SequenceCache):
        caches: tuple[SequenceCache, ...] = (raw,)
    elif isinstance(raw, Sequence) and not isinstance(raw, str | bytes):
        caches = tuple(raw)
    else:
        raise ValueError("sequences must be a SequenceCache or a sequence of SequenceCache objects")
    if not caches:
        raise ValueError("sequences must hold at least one SequenceCache")
    for index, cache in enumerate(caches):
        if not isinstance(cache, SequenceCache):
            raise ValueError(
                f"sequences[{index}] must be a SequenceCache, got {type(cache).__name__}"
            )
        if not cache.has_gt:
            raise ValueError(
                f"sequences[{index}] has no ground truth; the tuner needs it to score trials"
            )
        if fps is None and not cache.has_timestamps and cache.fps is None:
            raise ValueError(
                f"sequences[{index}] has no timestamps and no fps; pass fps=... to tune"
            )
    return caches


def _all_discrete(space: Mapping[str, Choice | FloatRange | IntRange]) -> bool:
    """Whether every entry is discrete (no `FloatRange`)."""
    return all(not isinstance(spec, FloatRange) for spec in space.values())


def _discrete_values(spec: Choice | IntRange) -> tuple[Any, ...]:
    """The candidate values of a discrete search space entry."""
    if isinstance(spec, IntRange):
        return spec.values()
    return tuple(spec.values)


def _grid_candidates(
    space: Mapping[str, Choice | FloatRange | IntRange],
) -> list[dict[str, Any]]:
    """The Cartesian product of a discrete space, in deterministic order."""
    names = list(space)
    choices: list[tuple[Any, ...]] = []
    for name in names:
        spec = space[name]
        if isinstance(spec, FloatRange):
            raise ValueError(
                f"space[{name!r}] is a continuous FloatRange; pass trials=... for random search"
            )
        choices.append(_discrete_values(spec))
    return [
        dict(zip(names, combination, strict=True)) for combination in itertools.product(*choices)
    ]


def _random_value(spec: Choice | FloatRange | IntRange, rng: np.random.Generator) -> Any:  # noqa: ANN401
    """Draw one value from a search space entry."""
    if isinstance(spec, FloatRange):
        if spec.log:
            value = math.exp(float(rng.uniform(math.log(spec.low), math.log(spec.high))))
        else:
            value = float(rng.uniform(spec.low, spec.high))
        return min(max(value, spec.low), spec.high)
    if isinstance(spec, IntRange):
        span = (spec.high - spec.low) // spec.step + 1
        return spec.low + int(rng.integers(0, span)) * spec.step
    values = tuple(spec.values)
    return values[int(rng.integers(0, len(values)))]


def _random_candidates(
    space: Mapping[str, Choice | FloatRange | IntRange],
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """``count`` deterministic random draws from ``space``."""
    rng = np.random.default_rng(seed)
    return [{name: _random_value(spec, rng) for name, spec in space.items()} for _ in range(count)]


def _replay(
    cache: SequenceCache,
    config: Config,
    fps: float | None,
    invalid: Invalid,
    on_bad_time: OnBadTime,
) -> tuple[list[Any], float]:
    """Replay one sequence and return its tracks and tracking seconds."""
    use_fps = fps if fps is not None else (None if cache.has_timestamps else cache.fps)
    tracker = Tracker(
        config,
        fps=use_fps,
        invalid=invalid,
        on_bad_time=on_bad_time,
        image_size=cache.image_size,
    )
    tracks: list[Any] = []
    start = time.perf_counter()
    for frame in cache:
        if use_fps is None:
            tracks.append(
                tracker.update(
                    frame.detections,
                    timestamp=frame.timestamp,
                    camera=frame.camera,
                    embeddings=frame.embeddings,
                )
            )
        else:
            tracks.append(
                tracker.update(
                    frame.detections,
                    camera=frame.camera,
                    embeddings=frame.embeddings,
                )
            )
    return tracks, time.perf_counter() - start


def _run_trial(
    params: Mapping[str, Any],
    config: Config,
    caches: tuple[SequenceCache, ...],
    *,
    metric: Metric,
    total_frames: int,
    iou_threshold: float,
    fps: float | None,
    invalid: Invalid,
    on_bad_time: OnBadTime,
) -> Trial:
    """Track and evaluate one config over every cached sequence."""
    predictions: list[list[Any]] = []
    elapsed = 0.0
    for cache in caches:
        tracks, seconds = _replay(cache, config, fps, invalid, on_bad_time)
        predictions.append(tracks)
        elapsed += seconds
    pairs = [
        (cache.ground_truth(), tracks) for cache, tracks in zip(caches, predictions, strict=True)
    ]
    metrics = evaluate_sequences(pairs, geometry=config.geometry, iou_threshold=iou_threshold)
    ms_per_frame = 1000.0 * elapsed / max(1, total_frames)
    objective = float(getattr(metrics, metric))
    return Trial(
        params=dict(params),
        config=config,
        metrics=metrics,
        ms_per_frame=ms_per_frame,
        objective=objective,
    )


def _pareto_frontier(trials: tuple[Trial, ...]) -> tuple[Trial, ...]:
    """The trials no other trial dominates, sorted by ascending time per frame."""
    kept: list[tuple[Trial, int]] = []
    for index, trial in enumerate(trials):
        dominated = False
        for other_index, other in enumerate(trials):
            if other_index == index:
                continue
            if (other.objective > trial.objective and other.ms_per_frame <= trial.ms_per_frame) or (
                other.objective >= trial.objective and other.ms_per_frame < trial.ms_per_frame
            ):
                dominated = True
                break
        if not dominated:
            kept.append((trial, index))
    kept.sort(key=lambda item: (item[0].ms_per_frame, -item[0].objective, item[1]))
    return tuple(trial for trial, _ in kept)


def tune(  # noqa: PLR0912
    base: Config | str,
    sequences: SequenceCache | Sequence[SequenceCache],
    space: Mapping[str, Choice | FloatRange | IntRange | Sequence[Any]],
    *,
    metric: Literal["hota", "mota", "idf1", "deta", "assa"] = "hota",
    trials: int | None = None,
    seed: int = 0,
    max_ms_per_frame: float | None = None,
    iou_threshold: float = 0.5,
    fps: float | None = None,
    invalid: Invalid = "raise",
    on_bad_time: OnBadTime = "raise",
    **preset_options: Any,  # noqa: ANN401
) -> TuneResult:
    """Search config fields for the best accuracy against speed.

    With only discrete entries (`Choice`, a plain sequence, or `IntRange`) and
    ``trials=None``, every combination of the Cartesian product is evaluated in
    deterministic order. Otherwise `trials` candidates are drawn with
    ``np.random.default_rng(seed)``, in the mapping's field order. A candidate
    whose values make an invalid config or tracker is skipped; `trials` counts
    draws, not valid trials. If no candidate is valid, `ValueError` is raised.

    Each trial is timed with `time.perf_counter` while replaying every frame
    through `Tracker`, and scored with `tracky.eval.evaluate_sequences` against
    each cache's ground truth. An explicit ``fps`` is passed to `Tracker` (and
    cached timestamps are then ignored); without it a cache's timestamps are
    used if it has them, otherwise its stored ``fps``.

    Args:
        base: a `Config` or a preset name, with ``**preset_options`` for a preset.
        sequences: one `SequenceCache` or a sequence of them. Each needs ground
            truth.
        space: maps dotted config field paths to a `Choice`, `FloatRange`,
            `IntRange`, or a plain list/tuple of candidate values.
        metric: the `EvalResult` field to maximize: ``"hota"``, ``"mota"``,
            ``"idf1"``, ``"deta"`` or ``"assa"``.
        trials: the number of random candidates. Required with a `FloatRange`;
            also switches an all-discrete space to random search.
        seed: the random generator's seed.
        max_ms_per_frame: optional speed budget. The best trial must be no
            slower than this.
        iou_threshold: minimum IoU for CLEAR MOT and IDF1, 0 to 1.
        fps: frames per second for `Tracker`, overriding cached timestamps.
        invalid: ``"raise"`` or ``"drop"``, passed to `Tracker`.
        on_bad_time: ``"raise"`` or ``"skip"``, passed to `Tracker`.
        **preset_options: keyword options for a preset ``base``.

    Returns:
        A `TuneResult` with every trial, the Pareto frontier and the best trial.
        If trials tie on ``metric``, the first in search order is the best.

    Raises:
        ConfigError: an unknown preset or option, a malformed config, or an
            unknown field path in ``space``.
        ValueError: an invalid argument, an empty space, a continuous range
            without ``trials``, a cache without ground truth, no valid trial,
            or no trial within ``max_ms_per_frame``.
    """
    if not isinstance(metric, str) or metric not in _METRICS:
        raise ValueError(f"metric must be one of {', '.join(_METRICS)}, got {metric!r}")
    checked_trials = _check_trials(trials)
    checked_budget = _check_budget(max_ms_per_frame)
    checked_threshold = _check_threshold(iou_threshold)
    checked_fps = _check_fps(fps)
    if invalid not in ("raise", "drop"):
        raise ConfigError(f"invalid must be 'raise' or 'drop', got {invalid!r}")
    if on_bad_time not in ("raise", "skip"):
        raise ConfigError(f"on_bad_time must be 'raise' or 'skip', got {on_bad_time!r}")

    normalized = _normalize_space(space)
    base_config = _base_config(base, preset_options)
    data = base_config.to_dict()
    for path in normalized:
        _validate_path(data, path)
    caches = _normalize_sequences(sequences, checked_fps)

    if checked_trials is None:
        if not _all_discrete(normalized):
            raise ValueError(
                "a continuous FloatRange needs trials=...; pass the number of random trials"
            )
        candidates = _grid_candidates(normalized)
    else:
        candidates = _random_candidates(normalized, checked_trials, seed)

    total_frames = sum(len(cache) for cache in caches)
    evaluated: list[Trial] = []
    for params in candidates:
        try:
            config = apply_overrides(base_config, params)
            trial = _run_trial(
                params,
                config,
                caches,
                metric=metric,
                total_frames=total_frames,
                iou_threshold=checked_threshold,
                fps=checked_fps,
                invalid=invalid,
                on_bad_time=on_bad_time,
            )
        except ConfigError:
            continue
        evaluated.append(trial)
    if not evaluated:
        raise ValueError(
            "no valid trials were evaluated; every candidate was an invalid config or tracker"
        )
    trials_tuple = tuple(evaluated)
    pareto = _pareto_frontier(trials_tuple)
    if checked_budget is None:
        # `max` keeps the first of equal trials. Time must not break ties: it varies.
        best = max(trials_tuple, key=lambda trial: trial.objective)
    else:
        within = [trial for trial in trials_tuple if trial.ms_per_frame <= checked_budget]
        if not within:
            raise ValueError(
                f"no trial meets max_ms_per_frame={checked_budget:g}; "
                "raise the budget or speed up the config"
            )
        best = max(within, key=lambda trial: trial.objective)
    return TuneResult(best=best, trials=trials_tuple, pareto=pareto, metric=metric)
