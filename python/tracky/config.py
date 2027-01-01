"""Typed, immutable tracker configs.

Every class checks its values when it is created and raises `ConfigError`.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

__all__ = [
    "BBSI",
    "Appearance",
    "AppearanceBonus",
    "AppearanceFloor",
    "AppearanceMemory",
    "AverageVelocity",
    "ClassOverride",
    "Confidence",
    "Config",
    "ConfigError",
    "ConstantVelocity",
    "Custom",
    "Direction",
    "Geometry",
    "HeightOverlap",
    "IoU",
    "Lifecycle",
    "Mahalanobis",
    "Match",
    "Score",
    "ScoreLevels",
    "Shape",
    "Stationary",
]

Detections = Literal["strong", "weak", "any"]
TrackState = Literal["tentative", "confirmed", "lost", "reentry"]
Geometry = Literal["axis_aligned", "oriented"]

TRACK_STATES: tuple[TrackState, ...] = ("tentative", "confirmed", "lost", "reentry")

_MAX_BUFFER = 100.0
_MAX_NOISE = 1e6
_MIN_NOISE = 1e-6
_MAX_COUNT = 1_000_000
_MAX_STEPS = 30
_MAX_PER_RADIAN = 10.0
_MAX_SHIFT = 100.0
_MAX_DISTANCE = 2.0  # a cosine distance, 1 - c for c from -1 to 1
_MAX_WEIGHT = 10.0
_MAX_BOOST = 2.0
_MAX_CLASS = 16_777_216
# Without overlap a BBSI is at most this, so only overlapping boxes are compared.
_MIN_BBSI = 1 / 3
_CLASS_OVERRIDE_FIELDS = (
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


class ConfigError(ValueError):
    """A config value is unknown, of the wrong type, out of range or impossible."""


def _number(
    name: str,
    value: object,
    low: float,
    high: float = math.inf,
    *,
    below_high: bool = False,
    above_low: bool = False,
) -> float:
    """Return ``value`` as a float in ``low..high``.

    The range excludes ``high`` if ``below_high`` and ``low`` if ``above_low``.
    """
    # bool is a subclass of int, but True is not a threshold.
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ConfigError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ConfigError(f"{name} must be finite, got {number}")
    if (
        number < low
        or (above_low and number == low)
        or number > high
        or (below_high and number == high)
    ):
        if high == math.inf:
            allowed = f"above {low:g}" if above_low else f"at least {low:g}"
        elif below_high:
            allowed = f"at least {low:g} and below {high:g}"
        elif above_low:
            allowed = f"above {low:g} and at most {high:.10g}"
        else:
            allowed = f"between {low:g} and {high:.10g}"
        raise ConfigError(f"{name} must be {allowed}, got {number}")
    return number


def _geometry(name: str, value: object) -> Geometry:
    if value == "axis_aligned":
        return "axis_aligned"
    if value == "oriented":
        return "oriented"
    raise ConfigError(f"{name} must be 'axis_aligned' or 'oriented', got {value!r}")


def _count(name: str, value: object, high: int = _MAX_COUNT) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ConfigError(f"{name} must be a whole number, got {value!r}")
    number = int(value)
    if not 1 <= number <= high:
        raise ConfigError(f"{name} must be between 1 and {high}, got {number}")
    return number


def _instance(name: str, value: object, kind: type) -> None:
    if not isinstance(value, kind):
        raise ConfigError(f"{name} must be a {kind.__name__}, got {value!r}")


def uses_appearance(config: Config) -> bool:
    """Whether some stage of ``config`` needs embeddings."""
    return any(
        isinstance(term, Appearance) for stage in config.stages for term in _terms(stage.similarity)
    ) or any(
        isinstance(preference, AppearanceFloor | AppearanceBonus)
        for stage in config.stages
        for preference in stage.prefer
    )


def uses_custom(config: Config) -> bool:
    """Whether some stage of ``config`` uses a `Custom` similarity."""
    return any(
        isinstance(term, Custom) for stage in config.stages for term in _terms(stage.similarity)
    )


def _sequence(name: str, value: object) -> tuple[Any, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise ConfigError(f"{name} must be a list or tuple, got {value!r}")
    return tuple(value)


class Similarity:
    """Base of the similarity terms. Terms are combined with ``*``."""

    __slots__ = ()

    def __mul__(self, other: object) -> Similarity:
        """Multiply the two similarities pair by pair."""
        if not isinstance(other, Similarity):
            return NotImplemented
        return Product((*_terms(self), *_terms(other)))


def _terms(similarity: Similarity) -> tuple[Similarity, ...]:
    return similarity.terms if isinstance(similarity, Product) else (similarity,)


@dataclass(frozen=True, slots=True)
class IoU(Similarity):
    """Intersection over union of the track's box and the detection, 0 to 1."""

    buffer: float = 0.0
    """Each side of both boxes grows by this fraction of the box's own width or height
    before comparing. No unit, 0 to 100."""
    track_box: Literal["predicted", "last_seen"] = "predicted"
    """Which box of the track: ``"predicted"`` by the motion model for this frame, or
    ``"last_seen"``, that of its latest matched detection."""

    def __post_init__(self) -> None:
        """Check the values."""
        object.__setattr__(self, "buffer", _number("IoU.buffer", self.buffer, 0.0, _MAX_BUFFER))
        if self.track_box not in ("predicted", "last_seen"):
            raise ConfigError(
                f"IoU.track_box must be 'predicted' or 'last_seen', got {self.track_box!r}"
            )

    def __repr__(self) -> str:
        """Show ``track_box`` only if it is not the usual one."""
        box = "" if self.track_box == "predicted" else f", track_box={self.track_box!r}"
        return f"IoU(buffer={self.buffer!r}{box})"


@dataclass(frozen=True, slots=True)
class BBSI(Similarity):
    """Like IoU, but also compares the widths, heights and centres of the two boxes.

    It is used instead of an `IoU`, between the track's predicted box and the
    detection. Boxes that do not overlap never match. A stage with it needs a
    ``min_similarity`` of at least 1/3.
    """


@dataclass(frozen=True, slots=True)
class Appearance(Similarity):
    """Similarity by looks alone: the cosine of the track's memory and the detection.

    A stage with it compares every track and detection of the stage, wherever their boxes
    are. The cosine is clamped to 0 to 1, and a pair with no vector on either side (a zero
    embedding row, or a track that has never been matched to a strong embedding) is never
    allowed. It reads the same `AppearanceMemory` as `AppearanceFloor` and
    `AppearanceBonus`, and can be multiplied by `Score`. An ``Appearance`` stage cannot also
    use `AppearanceFloor` or `AppearanceBonus`, since it already matches by appearance.
    """


@dataclass(frozen=True, slots=True)
class HeightOverlap(Similarity):
    """Vertical overlap of the track's box and the detection, 0 to 1.

    The length of their intersection along ``y`` over the length of their union along
    ``y``; 0 when the boxes do not overlap vertically. It only lowers a similarity, so
    it is multiplied with a spatial measure, `IoU` or `BBSI`, optionally with `Score`.
    It uses the same track box as that measure: the predicted box, or the last-seen one
    with ``IoU(track_box="last_seen")``. It cannot be used with `Appearance`.
    """


@dataclass(frozen=True, slots=True)
class Score(Similarity):
    """The detection's score, 0 to 1.

    It is only useful multiplied by an `IoU`, `BBSI` or `Appearance`.
    """


@dataclass(frozen=True, slots=True)
class Custom(Similarity):
    """A Python function scaling candidate pairs, called once per stage and frame.

    The function is called as ``fn(tracks, dets, pairs)`` only when the stage has
    candidate pairs, never once per pair. It returns one factor per pair, finite
    and in ``[0, 1]``, which multiplies the pair's similarity. A `Custom` term
    must be multiplied with an `IoU`, `BBSI` or `Appearance`, optionally with
    `HeightOverlap` and `Score`.

    ``tracks`` has ``ids`` (int64 ``[T]``), ``boxes`` (float32 ``[T, 4]``, x1,
    y1, x2, y2, or float32 ``[T, 5]``, cx, cy, w, h, angle, with an oriented
    geometry), ``scores`` (float32 ``[T]``), ``class_ids`` (int32 ``[T]``) and
    ``states`` (uint8 ``[T]``). ``dets`` has ``boxes`` (float32 ``[D, 4]`` or
    ``[D, 5]``), ``scores`` (float32 ``[D]``) and ``class_ids`` (int32 ``[D]``). ``pairs`` is
    int32 ``[K, 2]``, column 0 a row into ``tracks`` and column 1 a column into
    ``dets``. The returned array-like must become a 1D float32 array of length
    ``K`` with values in ``[0, 1]``.
    """

    fn: Callable[[Any, Any, npt.NDArray[np.int32]], npt.ArrayLike]
    """The callback ``fn(tracks, dets, pairs)``; see the class description."""

    def __post_init__(self) -> None:
        """Check that the callback is callable."""
        if not callable(self.fn):
            raise ConfigError(f"Custom.fn must be callable, got {self.fn!r}")

    def __repr__(self) -> str:
        """Show the callback by name when it has one."""
        name = getattr(self.fn, "__name__", None)
        if isinstance(name, str):
            return f"Custom({name})"
        return f"Custom({self.fn!r})"


def _term_order(term: Similarity) -> int:
    """The canonical place of a term in a product: measure, HeightOverlap, Score, Custom."""
    if isinstance(term, Custom):
        return 3
    if isinstance(term, Score):
        return 2
    return 1 if isinstance(term, HeightOverlap) else 0


@dataclass(frozen=True, slots=True)
class Product(Similarity):
    """Several similarity terms multiplied, as made by ``*``."""

    terms: tuple[Similarity, ...]
    """The factors, at least two, each an `IoU`, a `BBSI`, an `Appearance`, a
    `HeightOverlap`, a `Score` or a `Custom`. A measure comes first, then
    `HeightOverlap`, then `Score`, then `Custom`, so that the order of
    multiplication does not matter."""

    def __post_init__(self) -> None:
        """Check the values and put the terms in order."""
        for term in self.terms:
            if not isinstance(term, IoU | BBSI | Appearance | HeightOverlap | Score | Custom):
                raise ConfigError(
                    "a similarity term must be IoU, BBSI, Appearance, HeightOverlap, Score "
                    f"or Custom, got {term!r}"
                )
        heights = sum(isinstance(term, HeightOverlap) for term in self.terms)
        if heights > 1:
            raise ConfigError(
                f"a similarity product can hold only one HeightOverlap, got {heights}"
            )
        if heights and any(isinstance(term, Appearance) for term in self.terms):
            raise ConfigError(
                "HeightOverlap cannot be combined with Appearance: an Appearance stage has no boxes"
            )
        ordered = sorted(self.terms, key=_term_order)
        object.__setattr__(self, "terms", tuple(ordered))

    def __repr__(self) -> str:
        """Show the product as it is written."""
        return " * ".join(map(repr, self.terms))


@dataclass(frozen=True, slots=True, kw_only=True)
class ClassOverride:
    """Settings that one class changes from the tracker's global settings.

    Used in ``Config.per_class``. Every field that is None inherits the global value.
    At least one field must be set.
    """

    strong_score: float | None = None
    """Above this score a detection of this class is strong, 0 to 1. None inherits
    ``Config.scores.strong``."""
    weak_score: float | None = None
    """Above this score a detection of this class is weak, 0 to 1. None inherits
    ``Config.scores.weak``."""
    new_track_score: float | None = None
    """Above this score an unmatched strong detection of this class starts a track, 0 to 1.
    None inherits ``Config.scores.new_track``."""
    confirm_hits: int | None = None
    """Matches before a track of this class is confirmed, a count from 1 to 1,000,000.
    None inherits ``Config.lifecycle.confirm_hits``."""
    max_unseen_s: float | None = None
    """Seconds a lost track of this class stays unseen, finite and at least 0. None inherits
    ``Config.lifecycle.max_unseen_s``."""
    edge_unseen_s: float | None = None
    """Seconds a lost track of this class near the edge stays unseen, finite and at least 0.
    None inherits ``Config.lifecycle.edge_unseen_s``."""
    fade_s: float | None = None
    """Seconds over which a lost track of this class fades, finite and at least 0. 0 turns
    fading off for this class. None inherits ``Config.lifecycle.fade_s``."""
    fade_to: float | None = None
    """The lowest factor of fading for this class, 0 to 1. None inherits
    ``Config.lifecycle.fade_to``."""
    new_track_max_iou: float | None = None
    """Overlap above which a new track of this class is suppressed, above 0 and at most 1.
    None inherits ``Config.lifecycle.new_track_max_iou``."""

    def __post_init__(self) -> None:
        """Check the values."""
        for name in ("strong_score", "weak_score", "new_track_score"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _number(f"ClassOverride.{name}", value, 0.0, 1.0))
        if self.confirm_hits is not None:
            object.__setattr__(
                self, "confirm_hits", _count("ClassOverride.confirm_hits", self.confirm_hits)
            )
        for name in ("max_unseen_s", "edge_unseen_s", "fade_s"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _number(f"ClassOverride.{name}", value, 0.0))
        if self.fade_to is not None:
            object.__setattr__(
                self, "fade_to", _number("ClassOverride.fade_to", self.fade_to, 0.0, 1.0)
            )
        if self.new_track_max_iou is not None:
            object.__setattr__(
                self,
                "new_track_max_iou",
                _number(
                    "ClassOverride.new_track_max_iou",
                    self.new_track_max_iou,
                    0.0,
                    1.0,
                    above_low=True,
                ),
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class ScoreLevels:
    """Where a detection's score makes it strong, weak or ignored.

    Every limit means "above", never "equal to".
    """

    strong: float = 0.6
    """A detection with a score above this is strong. A score, 0 to 1."""
    weak: float = 0.1
    """Above this, and not strong, a detection is weak; at or below, it is ignored.
    A score, 0 to ``strong``."""
    new_track: float | None = None
    """An unmatched strong detection with a score above this starts a track. A score,
    ``strong`` to 1, or 0 to 1 if one of the two values below is not 0. None means
    the same as ``strong``; after creation this is always a float."""
    strong_per_tenfold: float = 0.0
    """Added to ``strong`` for every tenfold increase in the number of objects in the
    frame, -1 to 1. The result stays from ``weak`` to 1."""
    new_track_per_tenfold: float = 0.0
    """The same for ``new_track``, -1 to 1. The result stays from ``strong``, as
    adjusted, to 1."""

    def __post_init__(self) -> None:
        """Check the values."""
        strong = _number("ScoreLevels.strong", self.strong, 0.0, 1.0)
        weak = _number("ScoreLevels.weak", self.weak, 0.0, 1.0)
        new_track = strong
        if self.new_track is not None:
            new_track = _number("ScoreLevels.new_track", self.new_track, 0.0, 1.0)
        strong_step = _number("ScoreLevels.strong_per_tenfold", self.strong_per_tenfold, -1.0, 1.0)
        new_track_step = _number(
            "ScoreLevels.new_track_per_tenfold", self.new_track_per_tenfold, -1.0, 1.0
        )
        if weak > strong:
            raise ConfigError(
                f"ScoreLevels.weak must not be above ScoreLevels.strong ({strong}), got {weak}"
            )
        # With a step, the engine keeps new_track from falling below strong in each frame.
        if new_track < strong and not (strong_step or new_track_step):
            raise ConfigError(
                "ScoreLevels.new_track must not be below ScoreLevels.strong "
                f"({strong}), got {new_track}"
            )
        object.__setattr__(self, "strong", strong)
        object.__setattr__(self, "weak", weak)
        object.__setattr__(self, "new_track", new_track)
        object.__setattr__(self, "strong_per_tenfold", strong_step)
        object.__setattr__(self, "new_track_per_tenfold", new_track_step)


@dataclass(frozen=True, slots=True, kw_only=True)
class Direction:
    """A preference for detections that lie the way the track has been heading.

    Used in ``Match.prefer``. It never changes which pairs are allowed. Each allowed
    pair counts ``max(similarity - per_radian * angle, similarity / 1000)`` in the
    assignment, where ``angle``, 0 to pi, is between the direction the track was moving
    and the direction to the detection. So a direction only lowers a pair, and the floor
    keeps every allowed pair above 0.
    """

    per_radian: float = 0.2
    """How much a radian of angle counts against a similarity, 0 to 10."""
    steps: int = 3
    """How many of the track's earlier matches the directions span, a count from 1 to 30."""
    min_shift: float = 1.0
    """A movement shorter than this has no direction, so ``angle`` is 0. Sizes of the
    track's latest box, 0 to 100. Ours, not the paper's: 0 gives the paper's rule. A
    jitter of the detector can look like a direction when a person barely moves."""

    def __post_init__(self) -> None:
        """Check the values."""
        weight = _number("Direction.per_radian", self.per_radian, 0.0, _MAX_PER_RADIAN)
        object.__setattr__(self, "per_radian", weight)
        object.__setattr__(self, "steps", _count("Direction.steps", self.steps, _MAX_STEPS))
        shift = _number("Direction.min_shift", self.min_shift, 0.0, _MAX_SHIFT)
        object.__setattr__(self, "min_shift", shift)


@dataclass(frozen=True, slots=True, kw_only=True)
class AppearanceMemory:
    """How each track remembers its appearance: one vector, updated from strong matches.

    Stages with an `Appearance` similarity, or that prefer `AppearanceFloor` or
    `AppearanceBonus`, use it. The vector is the embedding that `Tracker.update` takes for
    each detection, scaled to length 1.
    A detection with a zero row has none. Only strong detections are read, so zero rows for
    the others are safe with the presets.
    """

    keep: float = 0.9
    """The weight of the old memory against the new embedding, 0 to 1. The paper's value
    for BoT-SORT is 0.9."""
    by_score: bool = False
    """True or False. If True, the score of a strong detection sets the weight: the old
    memory keeps all of its weight at the strong level, and ``keep`` at score 1, so a
    surer detection moves the memory further. From Deep OC-SORT, whose value is
    ``keep=0.95``. False keeps ``keep`` for every match."""
    refresh_s: float = 1.0
    """Seconds a stored appearance memory stays fresh for selective ReID. A detection
    overlapping one track is embedded again only when the track's last embedding is
    older than this. Finite, at least 0."""

    def __post_init__(self) -> None:
        """Check the values."""
        keep = _number("AppearanceMemory.keep", self.keep, 0.0, 1.0)
        _instance("AppearanceMemory.by_score", self.by_score, bool)
        refresh = _number("AppearanceMemory.refresh_s", self.refresh_s, 0.0)
        object.__setattr__(self, "keep", keep)
        object.__setattr__(self, "refresh_s", refresh)


@dataclass(frozen=True, slots=True, kw_only=True)
class AppearanceFloor:
    """A preference for pairs whose appearance is similar, used in ``Match.prefer``.

    A pair counts at least ``1 - (1 - c) / 2``, where ``c`` is the cosine of the track's
    memory and the detection's embedding, if its cosine distance ``1 - c`` is below
    ``max_distance`` and its similarity, before any fading of a lost track, is above
    ``min_iou``. It never changes which pairs are allowed. From BoT-SORT, Eqs. 12 and 13.
    """

    max_distance: float = 0.25
    """The cosine distance below which the floor applies, 0 to 2. The paper's value."""
    min_iou: float = 0.5
    """The similarity before fading above which the floor applies, 0 to 1. The paper's value."""

    def __post_init__(self) -> None:
        """Check the values."""
        distance = _number("AppearanceFloor.max_distance", self.max_distance, 0.0, _MAX_DISTANCE)
        minimum = _number("AppearanceFloor.min_iou", self.min_iou, 0.0, 1.0, below_high=True)
        object.__setattr__(self, "max_distance", distance)
        object.__setattr__(self, "min_iou", minimum)


@dataclass(frozen=True, slots=True, kw_only=True)
class AppearanceBonus:
    """A preference for a detection whose appearance stands out, used in ``Match.prefer``.

    Each pair has a bonus of ``(weight + (zt + zd) / 2) * max(c, 0)``, where ``c`` is the
    cosine of the track's memory and the detection's embedding. ``zt`` is how clearly the
    track has one favourite detection: the gap between its best and second best cosine over
    the detections of the stage, at most ``boost``. It counts for every pair of the
    track, not only the favourite. ``zd`` is the same for the detection over the tracks. The
    ``max`` is ours. From Deep OC-SORT, section 3.4.

    A pair's value is lowered by what its bonus lacks to the largest bonus among the allowed
    pairs of its track and of its detection, but never below a thousandth of it. So looks
    that do not tell the pairs apart change nothing, and two weak pairs cannot beat a strong
    one by collecting two bonuses. A pair without an embedding keeps its value. It never
    changes which pairs are allowed.
    """

    weight: float = 0.75
    """The constant part of the bonus, 0 to 10. The paper's value, for its MOT17 and
    MOT20 settings."""
    boost: float = 0.5
    """The largest gap that counts, 0 to 2. The paper's value."""

    def __post_init__(self) -> None:
        """Check the values."""
        weight = _number("AppearanceBonus.weight", self.weight, 0.0, _MAX_WEIGHT)
        boost = _number("AppearanceBonus.boost", self.boost, 0.0, _MAX_BOOST)
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "boost", boost)


@dataclass(frozen=True, slots=True, kw_only=True)
class Confidence:
    """A preference for detections whose score is close to the track's latest match.

    Used in ``Match.prefer``. It never changes which pairs are allowed. Each allowed
    pair's value is lowered by ``weight * abs(track_score - det_score)`` in the assignment,
    where ``track_score`` is the score of the track's latest matched detection and
    ``det_score`` is the detection's score, but never below a thousandth of it. Equal
    scores change nothing. From Hybrid-SORT's confidence cue (TCM, Yang et al.,
    AAAI 2024).
    """

    weight: float = 0.2
    """How much a score difference of 1 lowers a pair, 0 to 1."""

    def __post_init__(self) -> None:
        """Check the values."""
        weight = _number("Confidence.weight", self.weight, 0.0, 1.0)
        object.__setattr__(self, "weight", weight)


@dataclass(frozen=True, slots=True, kw_only=True)
class Shape:
    """A preference for detections whose box has a similar shape, used in ``Match.prefer``.

    Used in ``Match.prefer``. It never changes which pairs are allowed. Each allowed
    pair has a cue of ``weight * exp(-(dw + dh))``, where ``dw`` is
    ``abs(track_width - det_width) / max(track_width, det_width)`` and ``dh`` is the same
    for height; both are 0 when the larger size is not above 0. The pair's
    value is lowered by what its cue lacks to the largest cue among the allowed pairs of its
    track and of its detection, but never below a thousandth of it. From
    BoostTrack++'s shape similarity cue (Stanojevic and Todorovic, 2025).
    """

    weight: float = 0.25
    """The cue of an identical width and height, 0 to 10."""

    def __post_init__(self) -> None:
        """Check the values."""
        weight = _number("Shape.weight", self.weight, 0.0, _MAX_WEIGHT)
        object.__setattr__(self, "weight", weight)


@dataclass(frozen=True, slots=True, kw_only=True)
class Mahalanobis:
    """A preference for detections close to the predicted box in the Kalman metric.

    Used in ``Match.prefer``. It never changes which pairs are allowed. It needs
    `ConstantVelocity` motion, whose filter keeps the position variance of each box
    coordinate. Each allowed pair has a cue of
    ``weight * exp(-d2 / 9.4877)``, which lowers the pair as in `Shape`, where
    ``d2`` is the squared diagonal Mahalanobis distance between the predicted track box
    and the detection box in ``(cx, cy, w, h)``, over the innovation variance of each
    coordinate: the predicted position variance plus the measurement noise. The constant
    9.4877 is the 95% gate of a chi-squared distribution with 4 degrees of freedom. From
    BoostTrack++'s motion-uncertainty cue (Stanojevic and Todorovic, 2025).
    """

    weight: float = 0.25
    """The cue of a detection exactly at the predicted box, 0 to 10."""

    def __post_init__(self) -> None:
        """Check the values."""
        weight = _number("Mahalanobis.weight", self.weight, 0.0, _MAX_WEIGHT)
        object.__setattr__(self, "weight", weight)


_PREFERENCES = (Direction, Confidence, Shape, Mahalanobis, AppearanceFloor, AppearanceBonus)


@dataclass(frozen=True, slots=True, kw_only=True)
class Match:
    """One matching stage between the tracks and detections that earlier stages left."""

    dets: Detections = "strong"
    """Which detections: ``"strong"``, ``"weak"`` or ``"any"`` (both)."""
    tracks: Sequence[TrackState] = TRACK_STATES
    """Which tracks, by their state when the frame began: one or more of
    ``"tentative"``, ``"confirmed"``, ``"lost"`` and ``"reentry"``. Stored as a tuple
    in that order. ``"reentry"`` matches lost tracks that were carried out of view by
    a panning camera and kept for ``Lifecycle.reentry_unseen_s``."""
    similarity: Similarity = field(default_factory=IoU)
    """`IoU`, `BBSI` or `Appearance`, alone or multiplied by `HeightOverlap`,
    `Score` and/or `Custom`, with exactly one measure. `HeightOverlap` needs a spatial
    measure (`IoU` or `BBSI`) and can appear once. 0 to 1."""
    min_similarity: float = 0.2
    """A pair must have a similarity above this to match. At least 0, or 1/3 with
    `BBSI`, and below 1."""
    min_similarity_per_tenfold: float = 0.0
    """Added to ``min_similarity`` for every tenfold increase in the number of objects
    in the frame, -1 to 1. The result stays in the range above."""
    prefer: Sequence[
        Direction | Confidence | Shape | Mahalanobis | AppearanceFloor | AppearanceBonus
    ] = ()
    """What to prefer among the allowed pairs: any of one `Direction`, one `Confidence`,
    one `Shape`, one `Mahalanobis`, one `AppearanceFloor` and one `AppearanceBonus`, in
    any order. The order they are applied in is fixed. `AppearanceFloor` and
    `AppearanceBonus` cannot be used with an `Appearance` similarity. `Mahalanobis`
    needs `ConstantVelocity` motion. Stored as a tuple."""

    def __post_init__(self) -> None:
        """Check the values."""
        if self.dets not in ("strong", "weak", "any"):
            raise ConfigError(f"Match.dets must be 'strong', 'weak' or 'any', got {self.dets!r}")
        tracks = _sequence("Match.tracks", self.tracks)
        if (
            not tracks
            or any(state not in TRACK_STATES for state in tracks)
            or len(set(tracks)) != len(tracks)
        ):
            raise ConfigError(
                "Match.tracks must hold one or more of 'tentative', 'confirmed', 'lost' and "
                f"'reentry', each once, got {self.tracks!r}"
            )
        _instance("Match.similarity", self.similarity, Similarity)
        terms = _terms(self.similarity)
        measures = [term for term in terms if isinstance(term, IoU | BBSI | Appearance)]
        if len(measures) != 1:
            raise ConfigError(
                "Match.similarity needs exactly one IoU, BBSI or Appearance, got "
                f"{self.similarity!r}"
            )
        heights = [term for term in terms if isinstance(term, HeightOverlap)]
        if len(heights) > 1:
            raise ConfigError(
                f"Match.similarity can hold only one HeightOverlap, got {len(heights)}"
            )
        if heights and isinstance(measures[0], Appearance):
            raise ConfigError(
                "HeightOverlap cannot be combined with Appearance: an Appearance stage has no boxes"
            )
        minimum = _number("Match.min_similarity", self.min_similarity, 0.0, 1.0, below_high=True)
        if isinstance(measures[0], BBSI) and minimum < _MIN_BBSI:
            raise ConfigError(f"Match.min_similarity must be at least 1/3 with BBSI, got {minimum}")
        step = _number(
            "Match.min_similarity_per_tenfold", self.min_similarity_per_tenfold, -1.0, 1.0
        )
        prefer = _sequence("Match.prefer", self.prefer)
        for i, preference in enumerate(prefer):
            if not isinstance(preference, _PREFERENCES):
                raise ConfigError(
                    f"Match.prefer[{i}] must be a Direction, Confidence, Shape, Mahalanobis, "
                    f"AppearanceFloor or AppearanceBonus, got {preference!r}"
                )
        for kind in _PREFERENCES:
            count = sum(isinstance(preference, kind) for preference in prefer)
            if count > 1:
                raise ConfigError(f"Match.prefer can hold only one {kind.__name__}, got {count}")
        if isinstance(measures[0], Appearance) and any(
            isinstance(preference, AppearanceFloor | AppearanceBonus) for preference in prefer
        ):
            raise ConfigError(
                "Match.prefer cannot hold AppearanceFloor or AppearanceBonus when "
                "Match.similarity is Appearance: an Appearance stage already matches by "
                "appearance"
            )
        object.__setattr__(self, "tracks", tuple(s for s in TRACK_STATES if s in tracks))
        object.__setattr__(self, "min_similarity", minimum)
        object.__setattr__(self, "min_similarity_per_tenfold", step)
        object.__setattr__(self, "prefer", prefer)


@dataclass(frozen=True, slots=True, kw_only=True)
class Lifecycle:
    """When a track is confirmed and removed."""

    confirm_hits: int = 1
    """Matches in a row, counting the first detection, before a track is confirmed.
    A count, 1 to 1,000,000."""
    max_unseen_s: float = 1.0
    """A lost track is removed once it is unseen for longer than this. Seconds, at
    least 0; 0 removes it at its first miss."""
    new_track_max_iou: float = 1.0
    """A detection that would start a track is suppressed when its box overlaps a
    non-lost track more than this. No unit, above 0 and at most 1; 1 turns suppression
    off, so the default costs nothing."""
    max_tracks: int = 1000
    """Fixed memory limit: the most tracks held at once. A count, 1 to 1,000,000."""
    edge_margin: float = 0.0
    """A lost track last seen with its centre this close to a side of the image is
    removed after ``edge_unseen_s`` instead of ``max_unseen_s``. A fraction of the
    image's width or height, at least 0 and below 0.5; 0 turns it off. Above 0,
    `Tracker` needs ``image_size``."""
    edge_unseen_s: float = 1.0
    """``max_unseen_s`` for lost tracks near the edge. Seconds, at least 0."""
    fade_s: float = 0.0
    """Seconds over which a lost track fades. Its similarities are multiplied by
    ``exp(-unseen_s / fade_s)``, where ``unseen_s`` is the time since its last match,
    and by at least ``fade_to``. Seconds, at least 0; 0 turns fading off. See
    `docs/config.md`."""
    fade_to: float = 0.5
    """The lowest factor of fading. 0 to 1; 1 turns fading off."""
    reentry_unseen_s: float = 0.0
    """Seconds a lost track carried out of view by a panning camera stays unseen.
    Finite, at least 0; 0 turns border re-entry off. Needs ``image_size``, and ``camera=`` in
    `Tracker.update`, to act."""
    reentry_margin: float = 0.0
    """The border width, as a fraction of the image's width and height, at least 0 and
    below 0.5. A lost box crossing it is flagged away while the camera pans. 0 means
    the box edge crossing outside the image."""
    reentry_min_pan: float = 0.35
    """Camera pan speed from ``camera=``, in box heights per second, above which a border loss is
    treated as carried out of view. Finite, at least 0."""
    reentry_pan_tau_s: float = 3.0
    """Time constant of the pan speed smoothing, in seconds. Finite, above 0."""

    def __post_init__(self) -> None:
        """Check the values."""
        hits = _count("Lifecycle.confirm_hits", self.confirm_hits)
        unseen = _number("Lifecycle.max_unseen_s", self.max_unseen_s, 0.0)
        max_iou = _number(
            "Lifecycle.new_track_max_iou", self.new_track_max_iou, 0.0, 1.0, above_low=True
        )
        tracks = _count("Lifecycle.max_tracks", self.max_tracks)
        object.__setattr__(self, "confirm_hits", hits)
        object.__setattr__(self, "max_unseen_s", unseen)
        object.__setattr__(self, "new_track_max_iou", max_iou)
        object.__setattr__(self, "max_tracks", tracks)
        margin = _number("Lifecycle.edge_margin", self.edge_margin, 0.0, 0.5, below_high=True)
        edge_unseen = _number("Lifecycle.edge_unseen_s", self.edge_unseen_s, 0.0)
        object.__setattr__(self, "edge_margin", margin)
        object.__setattr__(self, "edge_unseen_s", edge_unseen)
        fade = _number("Lifecycle.fade_s", self.fade_s, 0.0)
        fade_to = _number("Lifecycle.fade_to", self.fade_to, 0.0, 1.0)
        object.__setattr__(self, "fade_s", fade)
        object.__setattr__(self, "fade_to", fade_to)
        reentry_unseen = _number("Lifecycle.reentry_unseen_s", self.reentry_unseen_s, 0.0)
        reentry_margin = _number(
            "Lifecycle.reentry_margin", self.reentry_margin, 0.0, 0.5, below_high=True
        )
        reentry_min_pan = _number("Lifecycle.reentry_min_pan", self.reentry_min_pan, 0.0)
        reentry_tau = _number(
            "Lifecycle.reentry_pan_tau_s", self.reentry_pan_tau_s, 0.0, above_low=True
        )
        object.__setattr__(self, "reentry_unseen_s", reentry_unseen)
        object.__setattr__(self, "reentry_margin", reentry_margin)
        object.__setattr__(self, "reentry_min_pan", reentry_min_pan)
        object.__setattr__(self, "reentry_pan_tau_s", reentry_tau)


@dataclass(frozen=True, slots=True, kw_only=True)
class ConstantVelocity:
    """Motion model: every box keeps moving and resizing at a constant speed.

    All values are standard deviations in box sizes (the width for ``x`` and ``w``,
    the height for ``y`` and ``h``), so one config works at any resolution.

    The defaults suit both fixed and moving cameras. `docs/motion-noise.md` in the
    repository says how they were chosen and gives better ones for fixed cameras.
    """

    position_noise: float = 0.35
    """How far the position drifts in one second. Box sizes, 0 to 1,000,000."""
    velocity_noise: float = 0.75
    """How much the speed changes in one second. Box sizes per second, 0 to 1,000,000."""
    detection_noise: float = 0.05
    """Error of a detected box. Box sizes, 0.000001 to 1,000,000."""
    start_position_noise: float = 0.05
    """Uncertainty of a new track's position. Box sizes, 0.000001 to 1,000,000."""
    start_velocity_noise: float = 1.0
    """Uncertainty of a new track's speed. Box sizes per second, 0 to 1,000,000."""
    replay_gaps: bool = False
    """True or False. If True, a track found again after missed frames is corrected as
    if it had been seen in them, moving in a straight line from its last detection to
    the new one."""
    noise_by_score: bool = False
    """True or False. If True, the measurement variance of each matched detection is
    multiplied by ``max(noise_score_scale * (1 - score), noise_score_floor)``, so a
    less sure detection moves the track less. From GIAOTracker's NSA Kalman idea."""
    noise_score_scale: float = 2.5
    """The multiplier of ``1 - score`` when ``noise_by_score`` is True. Finite and
    above 0; the factor and the floor are ours."""
    noise_score_floor: float = 0.25
    """The lowest multiplier of the measurement variance when ``noise_by_score`` is
    True. Finite and above 0. The floor is ours."""
    freeze_lost_size: bool = False
    """True or False. If True, a track missed on the previous frame keeps its width
    and height velocities at 0 while lost, so lost boxes stop resizing."""

    def __post_init__(self) -> None:
        """Check the values."""
        for name, low in (
            ("position_noise", 0.0),
            ("velocity_noise", 0.0),
            # Zero would leave the filter nothing to divide by.
            ("detection_noise", _MIN_NOISE),
            ("start_position_noise", _MIN_NOISE),
            ("start_velocity_noise", 0.0),
        ):
            value = _number(f"ConstantVelocity.{name}", getattr(self, name), low, _MAX_NOISE)
            object.__setattr__(self, name, value)
        _instance("ConstantVelocity.replay_gaps", self.replay_gaps, bool)
        _instance("ConstantVelocity.noise_by_score", self.noise_by_score, bool)
        _instance("ConstantVelocity.freeze_lost_size", self.freeze_lost_size, bool)
        scale = _number(
            "ConstantVelocity.noise_score_scale", self.noise_score_scale, 0.0, above_low=True
        )
        floor = _number(
            "ConstantVelocity.noise_score_floor", self.noise_score_floor, 0.0, above_low=True
        )
        object.__setattr__(self, "noise_score_scale", scale)
        object.__setattr__(self, "noise_score_floor", floor)


@dataclass(frozen=True, slots=True, kw_only=True)
class AverageVelocity:
    """Motion model: every box keeps the average speed of its latest matches.

    After a match the track's box is the detection's. Until the next one, its centre
    and size change at the average speed over its last ``steps`` matches, or as many as
    it has.
    """

    steps: int = 5
    """How many of the latest matches the speed is averaged over, a count from 1 to 30."""

    def __post_init__(self) -> None:
        """Check the values."""
        steps = _count("AverageVelocity.steps", self.steps, _MAX_STEPS)
        object.__setattr__(self, "steps", steps)


@dataclass(frozen=True, slots=True, kw_only=True)
class Stationary:
    """Motion model: a track's box stays at its latest detection until the next match."""


def _class_id(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ConfigError(f"{name} must be a whole number, got {value!r}")
    number = int(value)
    if not -_MAX_CLASS <= number <= _MAX_CLASS:
        raise ConfigError(f"{name} must be between -{_MAX_CLASS} and {_MAX_CLASS}, got {number}")
    return number


def _class_override(path: str, value: object) -> ClassOverride:
    if isinstance(value, ClassOverride):
        override = value
    elif isinstance(value, Mapping):
        allowed = ", ".join(_CLASS_OVERRIDE_FIELDS)
        values: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or key not in _CLASS_OVERRIDE_FIELDS:
                raise ConfigError(f"{path}.{key} is not a known field. Allowed: {allowed}")
            if item is None:
                raise ConfigError(f"{path}.{key} must not be null")
            values[key] = item
        override = ClassOverride(**values)
    else:
        raise ConfigError(f"{path} must be a ClassOverride or a mapping, got {value!r}")
    if all(getattr(override, field) is None for field in _CLASS_OVERRIDE_FIELDS):
        raise ConfigError(f"{path} must not be empty: set at least one override field")
    return override


def _per_class(
    value: object,
) -> tuple[tuple[int, ClassOverride], ...]:
    entries: list[tuple[int, ClassOverride]] = []
    seen: set[int] = set()

    def add(class_id: int, override: ClassOverride) -> None:
        if class_id in seen:
            raise ConfigError(f"Config.per_class holds class {class_id} more than once")
        seen.add(class_id)
        entries.append((class_id, override))

    if isinstance(value, Mapping):
        for key, item in value.items():
            class_id = _class_id("Config.per_class class ID", key)
            add(class_id, _class_override(f"Config.per_class[{class_id}]", item))
    else:
        pairs = _sequence("Config.per_class", value)
        for i, pair in enumerate(pairs):
            if isinstance(pair, str | bytes) or not isinstance(pair, Sequence) or len(pair) != 2:
                raise ConfigError(
                    f"Config.per_class[{i}] must be a (class_id, override) pair, got {pair!r}"
                )
            class_id = _class_id(f"Config.per_class[{i}] class ID", pair[0])
            add(
                class_id,
                _class_override(f"Config.per_class[{class_id}]", pair[1]),
            )
    entries.sort(key=lambda item: item[0])
    return tuple(entries)


def _class_groups(value: object, same_class: bool) -> tuple[tuple[int, ...], ...]:
    groups = _sequence("Config.class_groups", value)
    if not groups:
        return ()
    if not same_class:
        raise ConfigError(
            "Config.class_groups requires same_class=True; with same_class=False "
            "every class already matches"
        )
    result: list[tuple[int, ...]] = []
    seen: set[int] = set()
    for i, group in enumerate(groups):
        members = _sequence(f"Config.class_groups[{i}]", group)
        if len(members) < 2:
            raise ConfigError(
                f"Config.class_groups[{i}] must hold at least 2 class IDs, got {len(members)}"
            )
        ids: list[int] = []
        local: set[int] = set()
        for j, member in enumerate(members):
            class_id = _class_id(f"Config.class_groups[{i}][{j}]", member)
            if class_id in local:
                raise ConfigError(f"Config.class_groups[{i}] holds class {class_id} more than once")
            if class_id in seen:
                raise ConfigError(f"class {class_id} appears in more than one class group")
            local.add(class_id)
            ids.append(class_id)
        seen.update(local)
        result.append(tuple(sorted(ids)))
    result.sort(key=lambda group: group[0])
    return tuple(result)


@dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    """A whole tracker: what to do with each frame."""

    stages: Sequence[Match]
    """Matching stages, run in order. At least one; stored as a tuple."""
    scores: ScoreLevels = field(default_factory=ScoreLevels)
    """Which scores are strong, weak or ignored."""
    motion: ConstantVelocity | AverageVelocity | Stationary = field(
        default_factory=ConstantVelocity
    )
    """How tracks move between frames."""
    lifecycle: Lifecycle = field(default_factory=Lifecycle)
    """When tracks are confirmed and removed."""
    same_class: bool = True
    """True or False. If True, a track only matches detections of its own class."""
    appearance: AppearanceMemory = field(default_factory=AppearanceMemory)
    """How tracks remember their appearance. Only stages with an `Appearance` similarity
    or that prefer `AppearanceFloor` or `AppearanceBonus` use it. Other configs must leave
    it at its default."""
    per_class: (
        Mapping[int, ClassOverride | Mapping[str, Any]] | Sequence[tuple[int, ClassOverride]]
    ) = ()
    """Settings overridden for individual classes, mapping a class ID to a
    `ClassOverride` or a mapping of its fields. Stored as a sorted tuple of
    ``(class_id, ClassOverride)`` pairs."""
    class_groups: Sequence[Sequence[int]] = ()
    """Groups of class IDs that may share a track with `same_class=True`, each with at
    least two classes and no class in two groups. Stored as a sorted tuple of sorted
    tuples. Requires `same_class=True`."""
    geometry: Geometry = "axis_aligned"
    """The box geometry: ``"axis_aligned"`` with ``[x1, y1, x2, y2]`` boxes, or
    ``"oriented"`` with ``[cx, cy, w, h, angle]`` boxes. A tracker must be recreated to
    change it."""

    def __post_init__(self) -> None:
        """Check the values and how they fit together."""
        stages = _sequence("Config.stages", self.stages)
        if not stages:
            raise ConfigError("Config.stages must hold at least one Match")
        for i, stage in enumerate(stages):
            _instance(f"Config.stages[{i}]", stage, Match)
        _instance("Config.scores", self.scores, ScoreLevels)
        if not isinstance(self.motion, ConstantVelocity | AverageVelocity | Stationary):
            raise ConfigError(
                "Config.motion must be a ConstantVelocity, AverageVelocity or Stationary, "
                f"got {self.motion!r}"
            )
        if not isinstance(self.motion, ConstantVelocity) and any(
            isinstance(preference, Mahalanobis) for stage in stages for preference in stage.prefer
        ):
            raise ConfigError(
                "Mahalanobis needs ConstantVelocity motion, because only the Kalman filter "
                "keeps a position variance"
            )
        _instance("Config.lifecycle", self.lifecycle, Lifecycle)
        _instance("Config.same_class", self.same_class, bool)
        _instance("Config.appearance", self.appearance, AppearanceMemory)
        geometry = _geometry("Config.geometry", self.geometry)
        per_class = _per_class(self.per_class)
        class_groups = _class_groups(self.class_groups, self.same_class)
        object.__setattr__(self, "stages", stages)
        object.__setattr__(self, "geometry", geometry)
        object.__setattr__(self, "per_class", per_class)
        object.__setattr__(self, "class_groups", class_groups)
        self._check_class_overrides()
        self._check_detections()
        self._check_track_states()
        if self.appearance != AppearanceMemory() and not uses_appearance(self):
            raise ConfigError(
                "Config.appearance is set, but no stage uses appearance, so nothing would "
                "read it. Remove it, or add an Appearance similarity or an AppearanceFloor or "
                "AppearanceBonus to a Match"
            )

    def _class_overrides(self) -> tuple[tuple[int, ClassOverride], ...]:
        return cast(tuple[tuple[int, ClassOverride], ...], self.per_class)

    def _check_class_overrides(self) -> None:
        scores = self.scores
        assert scores.new_track is not None
        steps = scores.strong_per_tenfold != 0 or scores.new_track_per_tenfold != 0
        for class_id, override in self._class_overrides():
            strong = override.strong_score if override.strong_score is not None else scores.strong
            weak = override.weak_score if override.weak_score is not None else scores.weak
            new_track = (
                override.new_track_score
                if override.new_track_score is not None
                else scores.new_track
            )
            if weak > strong:
                raise ConfigError(
                    f"Config.per_class[{class_id}].weak_score must not be above its strong "
                    f"score ({strong}), got {weak}"
                )
            if not steps and new_track < strong:
                raise ConfigError(
                    f"Config.per_class[{class_id}].new_track_score must not be below its "
                    f"strong score ({strong}), got {new_track}"
                )

    def _check_detections(self) -> None:
        scores = self.scores
        can_have_weak = scores.weak < scores.strong or scores.strong_per_tenfold > 0
        if not can_have_weak:
            for _, override in self._class_overrides():
                strong = (
                    override.strong_score if override.strong_score is not None else scores.strong
                )
                weak = override.weak_score if override.weak_score is not None else scores.weak
                if weak < strong:
                    can_have_weak = True
                    break
        if can_have_weak and all(stage.dets == "strong" for stage in self.stages):
            raise ConfigError(
                "Config.scores can give weak detections, but no stage matches weak detections. "
                "Add Match(dets='weak') or set ScoreLevels.weak equal to strong and "
                "strong_per_tenfold to 0"
            )
        for i, stage in enumerate(self.stages):
            if stage.dets == "weak" and not can_have_weak:
                raise ConfigError(
                    f"Config.stages[{i}] matches weak detections, but ScoreLevels.weak equals "
                    "strong, so there are none"
                )

    def _check_track_states(self) -> None:
        possible = {"confirmed"}
        lifecycle = self.lifecycle
        overrides = self._class_overrides()
        if lifecycle.confirm_hits > 1 or any(
            (override.confirm_hits if override.confirm_hits is not None else lifecycle.confirm_hits)
            > 1
            for _, override in overrides
        ):
            possible.add("tentative")
        lost = lifecycle.max_unseen_s > 0 or any(
            (override.max_unseen_s if override.max_unseen_s is not None else lifecycle.max_unseen_s)
            > 0
            for _, override in overrides
        )
        if not lost and lifecycle.edge_margin:
            lost = lifecycle.edge_unseen_s > 0 or any(
                (
                    override.edge_unseen_s
                    if override.edge_unseen_s is not None
                    else lifecycle.edge_unseen_s
                )
                > 0
                for _, override in overrides
            )
        if lifecycle.reentry_unseen_s > 0:
            # An away track is Lost, and stays alive for re-entry even with max_unseen_s 0.
            lost = True
            possible.add("reentry")
        if lost:
            possible.add("lost")
        for i, stage in enumerate(self.stages):
            if not possible.intersection(stage.tracks):
                raise ConfigError(
                    f"Config.stages[{i}] matches only {' and '.join(stage.tracks)} tracks, but "
                    "this lifecycle never has any (tentative needs confirm_hits above 1, lost "
                    "needs max_unseen_s or reentry_unseen_s above 0, reentry needs "
                    "reentry_unseen_s above 0)"
                )

    def to_dict(self) -> dict[str, Any]:
        """Every value as plain dicts, lists, numbers and strings, with ``schema``."""
        from tracky import _saving  # noqa: PLC0415 (it imports this module)

        return _saving.to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Config:
        """Build a config from what `to_dict` returns. Every field must be present.

        Raises:
            ConfigError: a field is missing, unknown or invalid, or the schema is newer.
        """
        from tracky import _saving  # noqa: PLC0415

        return _saving.from_dict(data)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write every value to a ``.toml`` or ``.json`` file, chosen by the suffix."""
        from tracky import _saving  # noqa: PLC0415

        _saving.save(self, path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Config:
        """Read a ``.toml`` or ``.json`` file written by `save`.

        Raises:
            ConfigError: the suffix is unknown or the content is not a valid config.
            OSError: the file cannot be read.
        """
        from tracky import _saving  # noqa: PLC0415

        return _saving.load(path)
