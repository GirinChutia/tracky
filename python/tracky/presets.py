"""Ready-made configs of published trackers.

Where a paper gives no value, the choice is ours and is marked as such. The motion
noise of both presets is ours and still provisional; see `ConstantVelocity`.
"""

from collections.abc import Callable

from tracky.config import (
    Config,
    ConfigError,
    Lifecycle,
    Match,
    ScoreLevels,
    _count,
    _instance,
    _number,
)

__all__ = ["bytetrack", "sort"]


def _check_shared(
    min_iou: object, confirm_hits: object, max_unseen_s: object, same_class: object
) -> None:
    """Check the options both presets have, so that errors name the option."""
    _number("min_iou", min_iou, 0.0, 1.0, below_high=True)
    _count("confirm_hits", confirm_hits)
    _number("max_unseen_s", max_unseen_s, 0.0)
    _instance("same_class", same_class, bool)


def _check_order(low: str, low_value: float, high: str, high_value: float) -> None:
    """Raise if bytetrack's option ``high`` is below its option ``low``."""
    if high_value >= low_value:
        return
    defaults = bytetrack.__kwdefaults__ or {}
    shown = [
        f"{name} ({value}{', the default' if value == defaults[name] else ''})"
        for name, value in ((high, high_value), (low, low_value))
    ]
    raise ConfigError(f"{shown[0]} must not be below {shown[1]}")


def sort(
    *,
    min_score: float = 0.5,
    min_iou: float = 0.3,
    confirm_hits: int = 2,
    max_unseen_s: float = 0.0,
    same_class: bool = True,
) -> Config:
    """SORT: Bewley et al., "Simple Online and Realtime Tracking", ICIP 2016.

    One matching stage on IoU.

    Args:
        min_score: detections at or below this score are ignored, 0 to 1. Ours.
        min_iou: a pair must overlap more than this, at least 0 and below 1. Ours.
        confirm_hits: matches in a row before a track is confirmed, at least 1. The
            paper has a probation; its length is ours.
        max_unseen_s: seconds a track is kept without a match. 0, removal at the
            first miss, is from the paper.
        same_class: only match detections of the track's class. Ours.

    Any unmatched detection starts a track, as in the paper.
    """
    _number("min_score", min_score, 0.0, 1.0)
    _check_shared(min_iou, confirm_hits, max_unseen_s, same_class)
    return Config(
        scores=ScoreLevels(strong=min_score, weak=min_score),
        stages=[Match(dets="strong", min_similarity=min_iou)],
        lifecycle=Lifecycle(confirm_hits=confirm_hits, max_unseen_s=max_unseen_s),
        same_class=same_class,
    )


def bytetrack(
    *,
    strong_score: float = 0.6,
    weak_score: float = 0.1,
    new_track_score: float | None = None,
    min_iou: float = 0.2,
    confirm_hits: int = 1,
    max_unseen_s: float = 1.0,
    same_class: bool = True,
) -> Config:
    """ByteTrack: Zhang et al., "Multi-Object Tracking by Associating Every Detection Box", 2022.

    Strong detections are matched first, then weak ones to the tracks left over.

    Args:
        strong_score: a detection above this score is strong, 0 to 1. From the paper.
        weak_score: above this, and not strong, a detection is weak, 0 to
            ``strong_score``. Ours. Equal to ``strong_score``, there is no second stage.
        new_track_score: an unmatched strong detection above this starts a track,
            ``strong_score`` to 1. None means ``strong_score``; that any unmatched
            strong detection starts a track is from the paper.
        min_iou: a pair must overlap more than this in both stages, at least 0 and
            below 1. From the paper.
        confirm_hits: matches in a row before a track is confirmed, at least 1. 1, no
            probation, is from the paper.
        max_unseen_s: seconds a lost track is kept. The paper keeps it 30 frames,
            which is 1 second at 30 frames per second.
        same_class: only match detections of the track's class. Ours.
    """
    strong = _number("strong_score", strong_score, 0.0, 1.0)
    weak = _number("weak_score", weak_score, 0.0, 1.0)
    _check_order("weak_score", weak, "strong_score", strong)
    if new_track_score is not None:
        new_track = _number("new_track_score", new_track_score, 0.0, 1.0)
        _check_order("strong_score", strong, "new_track_score", new_track)
    _check_shared(min_iou, confirm_hits, max_unseen_s, same_class)
    scores = ScoreLevels(strong=strong_score, weak=weak_score, new_track=new_track_score)
    stages = [Match(dets="strong", min_similarity=min_iou)]
    if scores.weak < scores.strong:
        stages.append(Match(dets="weak", min_similarity=min_iou))
    return Config(
        scores=scores,
        stages=stages,
        lifecycle=Lifecycle(confirm_hits=confirm_hits, max_unseen_s=max_unseen_s),
        same_class=same_class,
    )


# The names `Tracker` accepts.
PRESETS: dict[str, Callable[..., Config]] = {"bytetrack": bytetrack, "sort": sort}
