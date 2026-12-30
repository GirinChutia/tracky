"""Fast, configurable object tracking for Python.

``Tracker("bytetrack", fps=30).update(dets)`` with ``dets`` as ``[N, 6]``:
x1, y1, x2, y2, score, class.
"""

from typing import TYPE_CHECKING, Never

from tracky import presets
from tracky._core import __version__
from tracky.calibrate import calibrate
from tracky.camera import CameraMotion
from tracky.config import (
    BBSI,
    Appearance,
    AppearanceBonus,
    AppearanceFloor,
    AppearanceMemory,
    AverageVelocity,
    ClassOverride,
    Confidence,
    Config,
    ConfigError,
    ConstantVelocity,
    Direction,
    HeightOverlap,
    IoU,
    Lifecycle,
    Mahalanobis,
    Match,
    Score,
    ScoreLevels,
    Shape,
    Stationary,
)
from tracky.presets import boosttrack, hybridsort, tracktrack
from tracky.tracker import Tracker
from tracky.tracks import Stats, Track, Tracks

__all__ = [
    "BBSI",
    "Appearance",
    "AppearanceBonus",
    "AppearanceFloor",
    "AppearanceMemory",
    "AverageVelocity",
    "CameraMotion",
    "ClassOverride",
    "Confidence",
    "Config",
    "ConfigError",
    "ConstantVelocity",
    "Direction",
    "HeightOverlap",
    "IoU",
    "Lifecycle",
    "Mahalanobis",
    "Match",
    "Score",
    "ScoreLevels",
    "Shape",
    "Stationary",
    "Stats",
    "Track",
    "Tracker",
    "Tracks",
    "__version__",
    "boosttrack",
    "calibrate",
    "hybridsort",
    "presets",
    "tracktrack",
]

# Hidden from type checkers, which would otherwise accept any attribute name.
if not TYPE_CHECKING:

    def __getattr__(name: str) -> Never:
        if name == "Custom":
            raise AttributeError(f"tracky.{name} comes in v0.2")
        raise AttributeError(f"module 'tracky' has no attribute {name!r}")
