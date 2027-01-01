"""Ultra-fast multi-object tracking, written in Rust with a Python API.

``Tracker("bytetrack", fps=30).update(dets)`` with ``dets`` as ``[N, 6]``:
x1, y1, x2, y2, score, class.
"""

from importlib import import_module
from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from tracky import adapters, cache, debug, draw, export, tune
    from tracky import eval as eval  # noqa: A004
    from tracky.eval import evaluate

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {"adapters", "cache", "debug", "draw", "eval", "export", "tune"}
)


def __getattr__(name: str) -> object:
    """Load the tool submodules on first access so ``import tracky`` stays fast."""
    if name in _LAZY_SUBMODULES:
        module = import_module(f"tracky.{name}")
        globals()[name] = module
        return module
    if name == "evaluate":
        fn: object = import_module("tracky.eval").evaluate
        globals()[name] = fn
        return fn
    raise AttributeError(f"module 'tracky' has no attribute {name!r}")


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
    "adapters",
    "boosttrack",
    "cache",
    "calibrate",
    "debug",
    "draw",
    "eval",
    "evaluate",
    "export",
    "hybridsort",
    "presets",
    "tracktrack",
    "tune",
]
