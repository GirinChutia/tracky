"""Typed, immutable tracker configs.

Every class checks its values when it is created and raises `ConfigError`.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any, Literal

__all__ = [
    "BBSI",
    "AverageVelocity",
    "Config",
    "ConfigError",
    "ConstantVelocity",
    "Direction",
    "IoU",
    "Lifecycle",
    "Match",
    "Score",
    "ScoreLevels",
    "Stationary",
]

Detections = Literal["strong", "weak", "any"]
TrackState = Literal["tentative", "confirmed", "lost"]

TRACK_STATES: tuple[TrackState, ...] = ("tentative", "confirmed", "lost")

_MAX_BUFFER = 100.0
_MAX_NOISE = 1e6
_MIN_NOISE = 1e-6
_MAX_COUNT = 1_000_000
_MAX_STEPS = 30
_MAX_PER_RADIAN = 10.0
_MAX_SHIFT = 100.0
# Without overlap a BBSI is at most this, so only overlapping boxes are compared.
_MIN_BBSI = 1 / 3


class ConfigError(ValueError):
    """A config value is unknown, of the wrong type, out of range or impossible."""


def _number(
    name: str,
    value: object,
    low: float,
    high: float = math.inf,
    *,
    below_high: bool = False,
) -> float:
    """Return ``value`` as a float in ``low..high``, without ``high`` if ``below_high``."""
    # bool is a subclass of int, but True is not a threshold.
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ConfigError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ConfigError(f"{name} must be finite, got {number}")
    if number < low or number > high or (below_high and number == high):
        if high == math.inf:
            allowed = f"at least {low:g}"
        elif below_high:
            allowed = f"at least {low:g} and below {high:g}"
        else:
            allowed = f"between {low:g} and {high:.10g}"
        raise ConfigError(f"{name} must be {allowed}, got {number}")
    return number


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
class Score(Similarity):
    """The detection's score, 0 to 1. It is only useful multiplied by an `IoU` or `BBSI`."""


@dataclass(frozen=True, slots=True)
class Product(Similarity):
    """Several similarity terms multiplied, as made by ``*``."""

    terms: tuple[Similarity, ...]
    """The factors, at least two, each an `IoU`, a `BBSI` or a `Score`. `Score` terms
    come last, so that the order of multiplication does not matter."""

    def __post_init__(self) -> None:
        """Check the values and put the terms in order."""
        for term in self.terms:
            if not isinstance(term, IoU | BBSI | Score):
                raise ConfigError(f"a similarity term must be IoU, BBSI or Score, got {term!r}")
        ordered = sorted(self.terms, key=lambda term: isinstance(term, Score))
        object.__setattr__(self, "terms", tuple(ordered))

    def __repr__(self) -> str:
        """Show the product as it is written."""
        return " * ".join(map(repr, self.terms))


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
class Match:
    """One matching stage between the tracks and detections that earlier stages left."""

    dets: Detections = "strong"
    """Which detections: ``"strong"``, ``"weak"`` or ``"any"`` (both)."""
    tracks: Sequence[TrackState] = TRACK_STATES
    """Which tracks, by their state when the frame began: one or more of
    ``"tentative"``, ``"confirmed"`` and ``"lost"``. Stored as a tuple in that order."""
    similarity: Similarity = field(default_factory=IoU)
    """`IoU` or `BBSI`, alone or multiplied by `Score`, with exactly one `IoU` or
    `BBSI`. 0 to 1."""
    min_similarity: float = 0.2
    """A pair must have a similarity above this to match. At least 0, or 1/3 with
    `BBSI`, and below 1."""
    min_similarity_per_tenfold: float = 0.0
    """Added to ``min_similarity`` for every tenfold increase in the number of objects
    in the frame, -1 to 1. The result stays in the range above."""
    prefer: Sequence[Direction] = ()
    """What to prefer among the allowed pairs: nothing, or one `Direction`. Stored as
    a tuple."""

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
                "Match.tracks must hold one or more of 'tentative', 'confirmed' and 'lost', "
                f"each once, got {self.tracks!r}"
            )
        _instance("Match.similarity", self.similarity, Similarity)
        boxes = [term for term in _terms(self.similarity) if isinstance(term, IoU | BBSI)]
        if len(boxes) != 1:
            raise ConfigError(
                f"Match.similarity needs exactly one IoU or BBSI, got {self.similarity!r}"
            )
        minimum = _number("Match.min_similarity", self.min_similarity, 0.0, 1.0, below_high=True)
        if isinstance(boxes[0], BBSI) and minimum < _MIN_BBSI:
            raise ConfigError(f"Match.min_similarity must be at least 1/3 with BBSI, got {minimum}")
        step = _number(
            "Match.min_similarity_per_tenfold", self.min_similarity_per_tenfold, -1.0, 1.0
        )
        prefer = _sequence("Match.prefer", self.prefer)
        for i, preference in enumerate(prefer):
            _instance(f"Match.prefer[{i}]", preference, Direction)
        if len(prefer) > 1:
            raise ConfigError(f"Match.prefer can hold only one Direction, got {len(prefer)}")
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
    max_tracks: int = 1000
    """Fixed memory limit: the most tracks held at once. A count, 1 to 1,000,000."""
    edge_margin: float = 0.0
    """A lost track last seen with its centre this close to a side of the image is
    removed after ``edge_unseen_s`` instead of ``max_unseen_s``. A fraction of the
    image's width or height, at least 0 and below 0.5; 0 turns it off. Above 0,
    `Tracker` needs ``image_size``."""
    edge_unseen_s: float = 1.0
    """``max_unseen_s`` for lost tracks near the edge. Seconds, at least 0."""

    def __post_init__(self) -> None:
        """Check the values."""
        hits = _count("Lifecycle.confirm_hits", self.confirm_hits)
        unseen = _number("Lifecycle.max_unseen_s", self.max_unseen_s, 0.0)
        tracks = _count("Lifecycle.max_tracks", self.max_tracks)
        object.__setattr__(self, "confirm_hits", hits)
        object.__setattr__(self, "max_unseen_s", unseen)
        object.__setattr__(self, "max_tracks", tracks)
        margin = _number("Lifecycle.edge_margin", self.edge_margin, 0.0, 0.5, below_high=True)
        edge_unseen = _number("Lifecycle.edge_unseen_s", self.edge_unseen_s, 0.0)
        object.__setattr__(self, "edge_margin", margin)
        object.__setattr__(self, "edge_unseen_s", edge_unseen)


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
        _instance("Config.lifecycle", self.lifecycle, Lifecycle)
        _instance("Config.same_class", self.same_class, bool)
        object.__setattr__(self, "stages", stages)
        self._check_detections()
        self._check_track_states()

    def _check_detections(self) -> None:
        has_weak_level = self.scores.weak < self.scores.strong
        # A rising strong level leaves weak detections in crowded frames, even if none before.
        can_have_weak = has_weak_level or self.scores.strong_per_tenfold > 0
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
        if self.lifecycle.confirm_hits > 1:
            possible.add("tentative")
        lifecycle = self.lifecycle
        if lifecycle.max_unseen_s > 0 or (lifecycle.edge_margin and lifecycle.edge_unseen_s):
            possible.add("lost")
        for i, stage in enumerate(self.stages):
            if not possible.intersection(stage.tracks):
                raise ConfigError(
                    f"Config.stages[{i}] matches only {' and '.join(stage.tracks)} tracks, but "
                    "this lifecycle never has any (tentative needs confirm_hits above 1, lost "
                    "needs max_unseen_s above 0)"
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
