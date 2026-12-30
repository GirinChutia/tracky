"""Fast, configurable object tracking for Python.

``Tracker("bytetrack", fps=30).update(dets)`` with ``dets`` as ``[N, 6]``:
x1, y1, x2, y2, score, class.
"""

from tracky import cache, debug, presets, tune
from tracky import eval as _eval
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
    Custom,
    Direction,
    Geometry,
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
from tracky.pool import StreamPool
from tracky.presets import boosttrack, hybridsort, tracktrack
from tracky.tracker import Tracker
from tracky.tracks import Stats, Track, Tracks

evaluate = _eval.evaluate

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
    "Stats",
    "StreamPool",
    "Track",
    "Tracker",
    "Tracks",
    "__version__",
    "boosttrack",
    "cache",
    "calibrate",
    "debug",
    "eval",
    "evaluate",
    "hybridsort",
    "presets",
    "tracktrack",
    "tune",
]
