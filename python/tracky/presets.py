"""Ready-made configs based on published trackers.

Where a paper gives no value, the choice is ours and is marked as such. The motion
noise of the presets with a Kalman filter is ours; see `ConstantVelocity`.
"""

from collections.abc import Callable
from dataclasses import replace

from tracky.config import (
    BBSI,
    Appearance,
    AppearanceBonus,
    AppearanceFloor,
    AppearanceMemory,
    AverageVelocity,
    Confidence,
    Config,
    ConfigError,
    ConstantVelocity,
    Direction,
    Geometry,
    HeightOverlap,
    IoU,
    Lifecycle,
    Mahalanobis,
    Match,
    ScoreLevels,
    Shape,
    Stationary,
    TrackState,
    _count,
    _geometry,
    _instance,
    _number,
    _sequence,
)

__all__ = [
    "boosttrack",
    "botsort",
    "bytetrack",
    "cbiou",
    "deepocsort",
    "hybridsort",
    "ocsort",
    "sfsort",
    "sort",
    "tracktrack",
    "tracky",
]


def _check_shared(
    min_iou: object, confirm_hits: object, max_unseen_s: object, same_class: object
) -> None:
    """Check the options all presets have, so that errors name the option."""
    _number("min_iou", min_iou, 0.0, 1.0, below_high=True)
    _count("confirm_hits", confirm_hits)
    _number("max_unseen_s", max_unseen_s, 0.0)
    _instance("same_class", same_class, bool)


def _check_appearance_options(
    preset: Callable[..., Config], appearance: bool, reid: bool = False, **given: object
) -> None:
    """Raise if an appearance option is changed although the preset does not use it."""
    if appearance:
        return
    defaults = preset.__kwdefaults__ or {}
    for name, value in given.items():
        # The memory weight and refresh also apply to the appearance-only re-identification
        # stage.
        if name in ("appearance_keep", "appearance_refresh_s") and reid and "reid" in defaults:
            continue
        if value != defaults[name]:
            needs = f"{preset.__name__}(appearance=True)"
            if name in ("appearance_keep", "appearance_refresh_s") and "reid" in defaults:
                needs += f" or {preset.__name__}(reid=True)"
            raise ConfigError(
                f"{name} ({value}) needs {needs}; without "
                "appearance it has no effect, so leave it at its default"
            )


def _check_reid_options(reid: bool, reid_min_similarity: float, max_unseen_s: float) -> None:
    """Raise if a re-identification option is set when it cannot have an effect."""
    if not reid:
        if reid_min_similarity != 0.75:
            raise ConfigError(
                f"reid_min_similarity ({reid_min_similarity}) needs reid=True; with reid False "
                "appearance-only re-identification is off and reid_min_similarity has no "
                "effect, so leave it at its default"
            )
        return
    if max_unseen_s == 0:
        raise ConfigError(
            "reid=True needs max_unseen_s above 0; with max_unseen_s 0 a lost track is "
            "removed at its first miss, so re-identification has nothing to match"
        )


def _check_fading_options(preset: Callable[..., Config], fade_s: float, fade_to: float) -> None:
    """Raise if ``fade_to`` is changed although ``fade_s`` 0 turns fading off."""
    if fade_s > 0:
        return
    defaults = preset.__kwdefaults__ or {}
    if fade_to != defaults["fade_to"]:
        raise ConfigError(
            f"fade_to ({fade_to}) needs fade_s above 0; with fade_s 0 fading is off and "
            "fade_to has no effect, so leave it at its default"
        )


def _check_order(
    preset: Callable[..., Config],
    low: str,
    low_value: float,
    high: str,
    high_value: float,
    *,
    advice: str = "",
) -> None:
    """Raise if the preset's option ``high`` is below its option ``low``."""
    if high_value >= low_value:
        return
    defaults = preset.__kwdefaults__ or {}
    shown = [
        f"{name} ({value}{', the default' if value == defaults[name] else ''})"
        for name, value in ((high, high_value), (low, low_value))
    ]
    raise ConfigError(f"{shown[0]} must not be below {shown[1]}{advice}")


def sort(
    *,
    min_score: float = 0.5,
    min_iou: float = 0.3,
    confirm_hits: int = 2,
    max_unseen_s: float = 0.0,
    same_class: bool = True,
    geometry: Geometry = "axis_aligned",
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
        geometry: the box geometry, ``"axis_aligned"`` or ``"oriented"``. Ours.
    """
    _number("min_score", min_score, 0.0, 1.0)
    _check_shared(min_iou, confirm_hits, max_unseen_s, same_class)
    geometry = _geometry("geometry", geometry)
    return Config(
        scores=ScoreLevels(strong=min_score, weak=min_score),
        stages=[Match(dets="strong", min_similarity=min_iou)],
        lifecycle=Lifecycle(confirm_hits=confirm_hits, max_unseen_s=max_unseen_s),
        same_class=same_class,
        geometry=geometry,
    )


def boosttrack(
    *,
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
) -> Config:
    """Based on BoostTrack++ (arXiv 2408.13003), Stanojevic and Todorovic, 2025.

    One matching stage takes every strong and weak detection over the predicted box
    enlarged by ``buffer``, and prefers pairs close in shape (`Shape`), close in the
    Kalman filter's motion metric (`Mahalanobis`), and, with ``appearance=True``, pairs
    whose embeddings stand out (`AppearanceBonus`). The motion is a constant-velocity
    Kalman filter, which supports ``camera=`` in ``update``. The paper's confidence boosts
    are left out.

    With ``appearance=True``, ``update`` needs ``embeddings=``, and each track's embedding
    is updated with a weight that depends on the detection's score. The appearance
    options then apply and must otherwise be left at their defaults.

    Args:
        strong_score: a detection above this score is strong, 0 to 1. Ours.
        weak_score: above this, and not strong, a detection is weak, 0 to
            ``strong_score``. Ours.
        new_track_score: an unmatched strong detection above this starts a track,
            ``strong_score`` to 1. Ours.
        min_iou: a pair must overlap more than this, at least 0 and below 1. Ours.
        buffer: each side of both boxes grows by this fraction of its own width or height
            before computing the similarity, 0 to 100. Ours.
        confirm_hits: matches in a row before a track is confirmed, at least 1. Ours.
        max_unseen_s: seconds a lost track is kept. Ours.
        shape_weight: how much a pair with identical width and height adds, 0 to 10. 0
            turns the shape cue off. Ours, from BoostTrack++'s shape similarity cue.
        mahalanobis_weight: how much a pair at the predicted box in the Kalman metric
            adds, 0 to 10. 0 turns the motion-uncertainty cue off. Ours, from
            BoostTrack++'s Mahalanobis cue.
        same_class: only match detections of the track's class. Ours.
        appearance: prefer pairs whose embeddings stand out, and take ``embeddings`` in
            ``update``. False, the default, uses boxes only, as the other
            ``appearance_`` options then have no effect and must be left alone.
        appearance_weight: the constant part of the appearance bonus, 0 to 10. From
            Deep OC-SORT.
        appearance_boost: the largest gap in cosine that counts for the bonus, 0 to 2.
            From Deep OC-SORT.
        appearance_keep: the weight of a track's old embedding, 0 to 1. From Deep
            OC-SORT, 0.95, with the weight then adapted by the score of the detection.
        appearance_refresh_s: seconds a stored appearance stays fresh for selective ReID,
            finite and at least 0. Ours.
        geometry: the box geometry, ``"axis_aligned"`` or ``"oriented"``. Ours.
    """
    strong = _number("strong_score", strong_score, 0.0, 1.0)
    weak = _number("weak_score", weak_score, 0.0, 1.0)
    _check_order(boosttrack, "weak_score", weak, "strong_score", strong)
    new_track = _number("new_track_score", new_track_score, 0.0, 1.0)
    _check_order(boosttrack, "strong_score", strong, "new_track_score", new_track)
    _check_shared(min_iou, confirm_hits, max_unseen_s, same_class)
    enlargement = _number("buffer", buffer, 0.0, 100.0)
    shape = _number("shape_weight", shape_weight, 0.0, 10.0)
    mahalanobis = _number("mahalanobis_weight", mahalanobis_weight, 0.0, 10.0)
    _instance("appearance", appearance, bool)
    weight = _number("appearance_weight", appearance_weight, 0.0, 10.0)
    boost = _number("appearance_boost", appearance_boost, 0.0, 2.0)
    keep = _number("appearance_keep", appearance_keep, 0.0, 1.0)
    refresh = _number("appearance_refresh_s", appearance_refresh_s, 0.0)
    _check_appearance_options(
        boosttrack,
        appearance,
        appearance_weight=weight,
        appearance_boost=boost,
        appearance_keep=keep,
        appearance_refresh_s=refresh,
    )
    geometry = _geometry("geometry", geometry)
    prefer: list[Shape | Mahalanobis | AppearanceBonus] = []
    if shape:
        prefer.append(Shape(weight=shape))
    if mahalanobis:
        prefer.append(Mahalanobis(weight=mahalanobis))
    if appearance:
        prefer.append(AppearanceBonus(weight=weight, boost=boost))
    return Config(
        scores=ScoreLevels(strong=strong, weak=weak, new_track=new_track),
        stages=[
            Match(
                dets="any",
                similarity=IoU(buffer=enlargement),
                min_similarity=min_iou,
                prefer=prefer,
            )
        ],
        motion=ConstantVelocity(),
        lifecycle=Lifecycle(confirm_hits=confirm_hits, max_unseen_s=max_unseen_s),
        same_class=same_class,
        appearance=(
            AppearanceMemory(keep=keep, by_score=True, refresh_s=refresh)
            if appearance
            else AppearanceMemory()
        ),
        geometry=geometry,
    )


def _tracks_with_tentative(confirm_hits: int) -> tuple[TrackState, ...]:
    """The tracks a weak or rescue stage takes: tentative ones only if they exist."""
    return ("tentative", "confirmed") if confirm_hits > 1 else ("confirmed",)


def _two_stage(
    preset: Callable[..., Config],
    *,
    strong_score: float,
    weak_score: float,
    new_track_score: float,
    min_iou: float,
    weak_min_iou: float,
    confirm_hits: int,
    max_unseen_s: float,
    new_track_max_iou: float,
    same_class: bool,
    appearance: bool,
    appearance_distance: float,
    appearance_min_iou: float,
    appearance_keep: float,
    appearance_refresh_s: float,
    fade_s: float = 0.0,
    fade_to: float = 0.5,
    reid: bool = False,
    reid_min_similarity: float = 0.75,
    geometry: Geometry = "axis_aligned",
) -> Config:
    """The matching of ``botsort``, checked with the names of ``preset``."""
    strong = _number("strong_score", strong_score, 0.0, 1.0)
    weak = _number("weak_score", weak_score, 0.0, 1.0)
    _check_order(preset, "weak_score", weak, "strong_score", strong)
    new_track = _number("new_track_score", new_track_score, 0.0, 1.0)
    _check_order(preset, "strong_score", strong, "new_track_score", new_track)
    _check_shared(min_iou, confirm_hits, max_unseen_s, same_class)
    weak_minimum = _number("weak_min_iou", weak_min_iou, 0.0, 1.0, below_high=True)
    max_iou = _number("new_track_max_iou", new_track_max_iou, 0.0, 1.0, above_low=True)
    _instance("appearance", appearance, bool)
    _instance("reid", reid, bool)
    reid_minimum = _number("reid_min_similarity", reid_min_similarity, 0.0, 1.0, below_high=True)
    _check_reid_options(reid, reid_minimum, _number("max_unseen_s", max_unseen_s, 0.0))
    distance = _number("appearance_distance", appearance_distance, 0.0, 2.0)
    floor_iou = _number("appearance_min_iou", appearance_min_iou, 0.0, 1.0, below_high=True)
    keep = _number("appearance_keep", appearance_keep, 0.0, 1.0)
    refresh = _number("appearance_refresh_s", appearance_refresh_s, 0.0)
    _check_appearance_options(
        preset,
        appearance,
        reid,
        appearance_distance=distance,
        appearance_min_iou=floor_iou,
        appearance_keep=keep,
        appearance_refresh_s=refresh,
    )
    geometry = _geometry("geometry", geometry)
    prefer = [AppearanceFloor(max_distance=distance, min_iou=floor_iou)] if appearance else []
    stages = [Match(dets="strong", min_similarity=min_iou, prefer=prefer)]
    if weak < strong:
        stages.append(
            Match(
                dets="weak",
                tracks=_tracks_with_tentative(confirm_hits),
                min_similarity=weak_minimum,
            )
        )
    if reid:
        stages.append(
            Match(
                dets="strong",
                tracks=("lost",),
                similarity=Appearance(),
                min_similarity=reid_minimum,
            )
        )
    return Config(
        scores=ScoreLevels(strong=strong, weak=weak, new_track=new_track),
        stages=stages,
        lifecycle=Lifecycle(
            confirm_hits=confirm_hits,
            max_unseen_s=max_unseen_s,
            new_track_max_iou=max_iou,
            fade_s=fade_s,
            fade_to=fade_to,
        ),
        same_class=same_class,
        appearance=(
            AppearanceMemory(keep=keep, refresh_s=refresh)
            if appearance or reid
            else AppearanceMemory()
        ),
        geometry=geometry,
    )


def botsort(
    *,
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
) -> Config:
    """BoT-SORT: Aharon et al., "BoT-SORT: Robust Associations Multi-Pedestrian Tracking", 2022.

    The association with boxes and with the camera's motion is always used. Strong
    detections are matched first, then weak ones to the tentative and confirmed tracks
    left over (confirmed only when ``confirm_hits`` is 1; ours). The camera's motion is
    given to ``update`` as ``camera=``, which moves the tracks before they are predicted.
    Without it, this is ``bytetrack`` with a higher bar for new tracks.

    With ``appearance=True``, the first stage also prefers pairs whose embeddings are
    similar (paper, 3.3), and ``update`` then needs ``embeddings=``. Only strong
    detections update a track's embedding, so weak ones cannot change it. Appearance is
    meant for people who cross each other. It chooses only among pairs whose boxes already
    overlap enough, and a track is gone after ``max_unseen_s``, so it does not find a person
    who reappears somewhere else. It costs one dot product per candidate pair. See
    ``docs/reid.md``.

    Args:
        strong_score: a detection above this score is strong, 0 to 1. From the paper.
        weak_score: above this, and not strong, a detection is weak, 0 to
            ``strong_score``. Ours. Equal to ``strong_score``, there is no second stage.
        new_track_score: an unmatched strong detection above this starts a track,
            ``strong_score`` to 1. From the paper.
        min_iou: a pair must overlap more than this in the first stage, at least 0 and
            below 1. The paper's value is 0.2.
        weak_min_iou: a pair must overlap more than this in the weak stage, at least 0 and
            below 1. Ours, 0.5 instead of the paper's second-stage rule of one threshold
            for both stages.
        confirm_hits: matches in a row before a track is confirmed, at least 1. 1, no
            probation, is from the paper; 2 is ours and suppresses tracks from a single
            detection.
        max_unseen_s: seconds a lost track is kept. The paper keeps it 30 frames, which
            is 1 second at 30 frames per second.
        new_track_max_iou: a new track is suppressed if its box overlaps a non-lost track
            more than this, above 0 and at most 1. 1 turns suppression off. Ours, from
            TrackTrack's Track-Aware Initialization; the 0.5 value is ours.
        same_class: only match detections of the track's class. Ours.
        appearance: prefer pairs with similar embeddings in the first stage, and take
            ``embeddings`` in ``update``. False, the default, uses boxes only, as the
            other ``appearance_`` options then have no effect and must be left alone.
        appearance_distance: the cosine distance below which the floor applies, 0 to 2.
            From the paper (Eq. 12).
        appearance_min_iou: the similarity before fading above which the floor applies, 0 to 1.
            From the paper (Eq. 13).
        appearance_keep: the weight of a track's old embedding against a new one, 0 to 1.
            From the paper, 0.9. Only strong detections change it.
        appearance_refresh_s: seconds a stored appearance stays fresh for selective ReID,
            finite and at least 0. Ours.
        geometry: the box geometry, ``"axis_aligned"`` or ``"oriented"``. Ours.
    """
    return _two_stage(
        botsort,
        strong_score=strong_score,
        weak_score=weak_score,
        new_track_score=new_track_score,
        min_iou=min_iou,
        weak_min_iou=weak_min_iou,
        confirm_hits=confirm_hits,
        max_unseen_s=max_unseen_s,
        new_track_max_iou=new_track_max_iou,
        same_class=same_class,
        appearance=appearance,
        appearance_distance=appearance_distance,
        appearance_min_iou=appearance_min_iou,
        appearance_keep=appearance_keep,
        appearance_refresh_s=appearance_refresh_s,
        geometry=geometry,
    )


def tracky(
    *,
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
) -> Config:
    """tracky: our own preset, chosen by our benchmarks. Not a published method.

    S2: four matching stages on ``IoU() * HeightOverlap()`` with constant-velocity
    motion, then a border re-entry stage when ``reentry_unseen_s`` is above 0. Confirmed
    and lost tracks match strong detections first, then confirmed tracks match weak
    ones, then tentative tracks match strong ones, and a rescue stage matches tentative
    and confirmed tracks on enlarged boxes. Lost tracks that leave at an image border
    while the camera pans are kept for ``reentry_unseen_s`` seconds and matched on their
    last-seen box. New tracks are suppressed on top of live tracks, and lost tracks are
    kept 1.5 seconds otherwise. Measurement variance scales with the detection's score,
    and lost boxes stop resizing. The stage layout and these values are ours. Optional
    fading of lost tracks and appearance-only re-identification remain available.

    The design and evidence are in ``docs/decisions/0010-tracky-preset-v2.md``, which
    replaces decision 0006. Sources: BYTE's weak stage, Hybrid-SORT's height overlap,
    TrackTrack's start suppression and tentative-last staging, C-BIoU's enlarged rescue
    boxes, and NSA Kalman (GIAOTracker) for score-scaled measurement noise.

    Args:
        strong_score: a detection above this score is strong, 0 to 1. From BoT-SORT.
        weak_score: above this, and not strong, a detection is weak, 0 to
            ``strong_score``. Ours, as in ``botsort``.
        new_track_score: an unmatched strong detection above this starts a track,
            ``strong_score`` to 1. From BoT-SORT.
        min_iou: a pair must have a similarity above this in the first and rescue stages,
            at least 0 and below 1. Ours.
        weak_min_iou: a pair must have a similarity above this in the weak stage, at
            least 0 and below 1. Ours.
        tentative_min_iou: a pair must have a similarity above this in the tentative
            stage, at least 0 and below 1. Ours.
        rescue_buffer: each side of both boxes grows by this fraction before the rescue
            stage, 0 to 100. 0 turns the rescue stage off. Ours, from C-BIoU.
        confirm_hits: matches in a row before a track is confirmed, at least 1. Ours.
        max_unseen_s: seconds a lost track is kept, at least 0. Ours.
        new_track_max_iou: a new track is suppressed if its box overlaps a non-lost track
            more than this, above 0 and at most 1. 1 turns suppression off. Ours, from
            TrackTrack's Track-Aware Initialization.
        fade_s: seconds over which a lost track fades: its similarities are multiplied by
            ``exp(-unseen_s / fade_s)``, down to ``fade_to``. 0 turns fading off. Ours,
            from decision 0006.
        fade_to: the lowest factor of fading, 0 to 1. Only with ``fade_s`` above 0;
            otherwise it must be left at its default.
        reentry_unseen_s: seconds a lost track carried out of view by a panning camera
            is kept for border re-entry, finite and at least 0. 0 removes the re-entry
            stage. Needs ``image_size`` in `Tracker` to act. Ours.
        reentry_margin: border width for border re-entry, a fraction of the image, at
            least 0 and below 0.5. Ours.
        reentry_min_pan: camera pan speed above which a border loss is kept for
            re-entry, in box heights per second, finite and at least 0. Ours.
        reentry_pan_tau_s: time constant of the pan speed smoothing, in seconds, finite
            and above 0. Ours.
        same_class: only match detections of the track's class. Ours.
        appearance: prefer pairs with similar embeddings in the first and tentative
            stages, and take ``embeddings`` in ``update``. As in ``botsort``.
        appearance_distance: the cosine distance below which the floor applies, 0 to 2.
            From BoT-SORT (Eq. 12).
        appearance_min_iou: the similarity before fading above which the floor applies, 0 to 1.
            From BoT-SORT (Eq. 13).
        appearance_keep: the weight of a track's old embedding against a new one, 0 to 1.
            From BoT-SORT, 0.9. Allowed with ``appearance=True`` or ``reid=True``.
        appearance_refresh_s: seconds a stored appearance stays fresh for selective ReID,
            finite and at least 0. Allowed with ``appearance=True`` or ``reid=True``. Ours.
        reid: find lost people again by their looks alone, even in another place. True adds
            a final stage that matches lost tracks to strong detections by `Appearance`
            similarity, and takes ``embeddings`` in ``update``. False, the default, leaves
            the preset unchanged. Needs ``max_unseen_s`` above 0.
        reid_min_similarity: the appearance cosine a re-identification pair must exceed, at
            least 0 and below 1. 0.75 matches BoT-SORT's cosine distance 0.25 (1 - 0.25),
            conservative for a match without boxes. Only with ``reid=True``; otherwise it
            must be left at its default.
        geometry: the box geometry, ``"axis_aligned"`` or ``"oriented"``. Ours.
    """
    strong = _number("strong_score", strong_score, 0.0, 1.0)
    weak = _number("weak_score", weak_score, 0.0, 1.0)
    _check_order(tracky, "weak_score", weak, "strong_score", strong)
    new_track = _number("new_track_score", new_track_score, 0.0, 1.0)
    _check_order(tracky, "strong_score", strong, "new_track_score", new_track)
    _check_shared(min_iou, confirm_hits, max_unseen_s, same_class)
    weak_minimum = _number("weak_min_iou", weak_min_iou, 0.0, 1.0, below_high=True)
    tentative_minimum = _number("tentative_min_iou", tentative_min_iou, 0.0, 1.0, below_high=True)
    rescue = _number("rescue_buffer", rescue_buffer, 0.0, 100.0)
    max_iou = _number("new_track_max_iou", new_track_max_iou, 0.0, 1.0, above_low=True)
    fade = _number("fade_s", fade_s, 0.0)
    fade_floor = _number("fade_to", fade_to, 0.0, 1.0)
    _check_fading_options(tracky, fade, fade_floor)
    reentry = _number("reentry_unseen_s", reentry_unseen_s, 0.0)
    reentry_edge = _number("reentry_margin", reentry_margin, 0.0, 0.5, below_high=True)
    reentry_pan = _number("reentry_min_pan", reentry_min_pan, 0.0)
    reentry_tau = _number("reentry_pan_tau_s", reentry_pan_tau_s, 0.0, above_low=True)
    _instance("appearance", appearance, bool)
    _instance("reid", reid, bool)
    reid_minimum = _number("reid_min_similarity", reid_min_similarity, 0.0, 1.0, below_high=True)
    _check_reid_options(reid, reid_minimum, max_unseen_s)
    distance = _number("appearance_distance", appearance_distance, 0.0, 2.0)
    floor_iou = _number("appearance_min_iou", appearance_min_iou, 0.0, 1.0, below_high=True)
    keep = _number("appearance_keep", appearance_keep, 0.0, 1.0)
    refresh = _number("appearance_refresh_s", appearance_refresh_s, 0.0)
    _check_appearance_options(
        tracky,
        appearance,
        reid,
        appearance_distance=distance,
        appearance_min_iou=floor_iou,
        appearance_keep=keep,
        appearance_refresh_s=refresh,
    )
    geometry = _geometry("geometry", geometry)
    similarity = IoU() * HeightOverlap()
    prefer = [AppearanceFloor(max_distance=distance, min_iou=floor_iou)] if appearance else []
    stages = [
        Match(
            dets="strong",
            tracks=("confirmed", "lost") if max_unseen_s > 0 else ("confirmed",),
            similarity=similarity,
            min_similarity=min_iou,
            prefer=prefer,
        )
    ]
    if weak < strong:
        stages.append(
            Match(
                dets="weak",
                tracks=("confirmed",),
                similarity=similarity,
                min_similarity=weak_minimum,
            )
        )
    if confirm_hits > 1:
        stages.append(
            Match(
                dets="strong",
                tracks=("tentative",),
                similarity=similarity,
                min_similarity=tentative_minimum,
                prefer=prefer,
            )
        )
    if rescue > 0:
        stages.append(
            Match(
                dets="strong",
                tracks=_tracks_with_tentative(confirm_hits),
                similarity=IoU(buffer=rescue) * HeightOverlap(),
                min_similarity=min_iou,
            )
        )
    if reentry > 0:
        stages.append(
            Match(
                dets="strong",
                tracks=("reentry",),
                similarity=IoU(buffer=0.3, track_box="last_seen") * HeightOverlap(),
                min_similarity=0.05,
            )
        )
    if reid:
        stages.append(
            Match(
                dets="strong",
                tracks=("lost",),
                similarity=Appearance(),
                min_similarity=reid_minimum,
            )
        )
    return Config(
        scores=ScoreLevels(strong=strong, weak=weak, new_track=new_track),
        stages=stages,
        motion=ConstantVelocity(
            position_noise=0.25,
            noise_by_score=True,
            noise_score_scale=2.5,
            noise_score_floor=0.25,
            freeze_lost_size=True,
        ),
        lifecycle=Lifecycle(
            confirm_hits=confirm_hits,
            max_unseen_s=max_unseen_s,
            new_track_max_iou=max_iou,
            fade_s=fade,
            fade_to=fade_floor,
            reentry_unseen_s=reentry,
            reentry_margin=reentry_edge,
            reentry_min_pan=reentry_pan,
            reentry_pan_tau_s=reentry_tau,
        ),
        same_class=same_class,
        appearance=(
            AppearanceMemory(keep=keep, refresh_s=refresh)
            if appearance or reid
            else AppearanceMemory()
        ),
        geometry=geometry,
    )


def bytetrack(
    *,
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
) -> Config:
    """ByteTrack: Zhang et al., "Multi-Object Tracking by Associating Every Detection Box", 2022.

    Strong detections are matched first, then weak ones to the tentative and confirmed
    tracks left over (confirmed only when ``confirm_hits`` is 1). Keeping weak
    detections away from lost tracks is ours.

    Args:
        strong_score: a detection above this score is strong, 0 to 1. From the paper.
        weak_score: above this, and not strong, a detection is weak, 0 to
            ``strong_score``. Ours. Equal to ``strong_score``, there is no second stage.
        new_track_score: an unmatched strong detection above this starts a track,
            ``strong_score`` to 1. None means ``strong_score``; that any unmatched
            strong detection starts a track is from the paper.
        min_iou: a pair must overlap more than this in the strong stage, at least 0 and
            below 1. From the paper.
        weak_min_iou: a pair must overlap more than this in the weak stage, at least 0 and
            below 1. Ours, 0.5 instead of the paper's one threshold for both stages.
        confirm_hits: matches in a row before a track is confirmed, at least 1. Ours, 2;
            the paper has no probation.
        max_unseen_s: seconds a lost track is kept. The paper keeps it 30 frames,
            which is 1 second at 30 frames per second.
        new_track_max_iou: a new track is suppressed if its box overlaps a non-lost track
            more than this, above 0 and at most 1. 1 turns suppression off. Ours, from
            TrackTrack's Track-Aware Initialization; the 0.5 value is ours.
        same_class: only match detections of the track's class. Ours.
        geometry: the box geometry, ``"axis_aligned"`` or ``"oriented"``. Ours.
    """
    strong = _number("strong_score", strong_score, 0.0, 1.0)
    weak = _number("weak_score", weak_score, 0.0, 1.0)
    _check_order(bytetrack, "weak_score", weak, "strong_score", strong)
    if new_track_score is not None:
        new_track = _number("new_track_score", new_track_score, 0.0, 1.0)
        _check_order(bytetrack, "strong_score", strong, "new_track_score", new_track)
    _check_shared(min_iou, confirm_hits, max_unseen_s, same_class)
    weak_minimum = _number("weak_min_iou", weak_min_iou, 0.0, 1.0, below_high=True)
    max_iou = _number("new_track_max_iou", new_track_max_iou, 0.0, 1.0, above_low=True)
    geometry = _geometry("geometry", geometry)
    scores = ScoreLevels(strong=strong_score, weak=weak_score, new_track=new_track_score)
    stages = [Match(dets="strong", min_similarity=min_iou)]
    if scores.weak < scores.strong:
        stages.append(
            Match(
                dets="weak",
                tracks=_tracks_with_tentative(confirm_hits),
                min_similarity=weak_minimum,
            )
        )
    return Config(
        scores=scores,
        stages=stages,
        lifecycle=Lifecycle(
            confirm_hits=confirm_hits, max_unseen_s=max_unseen_s, new_track_max_iou=max_iou
        ),
        same_class=same_class,
        geometry=geometry,
    )


def ocsort(
    *,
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
) -> Config:
    """OC-SORT: Cao et al., "Observation-Centric SORT", CVPR 2023.

    Two matching stages on IoU, followed by a rescue stage on enlarged boxes for
    tentative and confirmed tracks (confirmed only when ``confirm_hits`` is 1; ours). The
    first uses the predicted box and prefers detections that lie the way the track was
    heading. The second compares the detections left over with where each track was last
    seen. A track found again has its filter corrected over the frames it missed.

    Args:
        min_score: detections at or below this score are ignored, 0 to 1. From the
            paper.
        min_iou: a pair must overlap more than this in the first two stages, at least 0
            and below 1. From the paper.
        direction_weight: how much the direction counts in the first stage, per
            radian, 0 to 10. 0 turns it off. From the paper.
        direction_steps: how many earlier matches a direction spans, 1 to 30. From
            the paper.
        direction_min_shift: a movement shorter than this, in sizes of the track's
            latest box, has no direction, 0 to 100. Ours, not the paper's: 0 gives
            the paper's rule.
        rescue_buffer: each side of both boxes grows by this fraction before the final
            rescue stage, 0 to 100. 0 turns the rescue stage off. Ours, from C-BIoU;
            the 0.5 value is ours.
        rescue_min_iou: a pair must overlap more than this in the rescue stage, at least
            0 and below 1. Ours, 0.2.
        confirm_hits: matches in a row before a track is confirmed, at least 1. Ours, 2;
            the paper's Algorithm 1 has no probation, though its KITTI experiments mention
            SORT's minimum hits.
        max_unseen_s: seconds a lost track is kept. Ours.
        new_track_max_iou: a new track is suppressed if its box overlaps a non-lost track
            more than this, above 0 and at most 1. 1 turns suppression off. Ours, from
            TrackTrack's Track-Aware Initialization; the 0.5 value is ours.
        same_class: only match detections of the track's class. Ours.

    Any unmatched detection above ``min_score`` starts a track.
        geometry: the box geometry, ``"axis_aligned"`` or ``"oriented"``. Ours.
    """
    _number("min_score", min_score, 0.0, 1.0)
    _check_shared(min_iou, confirm_hits, max_unseen_s, same_class)
    weight = _number("direction_weight", direction_weight, 0.0, 10.0)
    steps = _count("direction_steps", direction_steps, 30)
    shift = _number("direction_min_shift", direction_min_shift, 0.0, 100.0)
    rescue = _number("rescue_buffer", rescue_buffer, 0.0, 100.0)
    rescue_minimum = _number("rescue_min_iou", rescue_min_iou, 0.0, 1.0, below_high=True)
    max_iou = _number("new_track_max_iou", new_track_max_iou, 0.0, 1.0, above_low=True)
    geometry = _geometry("geometry", geometry)
    prefer = [Direction(per_radian=weight, steps=steps, min_shift=shift)] if weight else []
    stages = [
        Match(min_similarity=min_iou, prefer=prefer),
        Match(similarity=IoU(track_box="last_seen"), min_similarity=min_iou),
    ]
    if rescue > 0:
        stages.append(
            Match(
                dets="strong",
                tracks=_tracks_with_tentative(confirm_hits),
                similarity=IoU(buffer=rescue),
                min_similarity=rescue_minimum,
            )
        )
    return Config(
        scores=ScoreLevels(strong=min_score, weak=min_score),
        stages=stages,
        motion=ConstantVelocity(replay_gaps=True),
        lifecycle=Lifecycle(
            confirm_hits=confirm_hits, max_unseen_s=max_unseen_s, new_track_max_iou=max_iou
        ),
        same_class=same_class,
        geometry=geometry,
    )


def deepocsort(
    *,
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
) -> Config:
    """Deep OC-SORT: Maggiolino et al., 2023.

    The paper is "Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification".

    It is ``ocsort`` with appearance. The first stage also gives a bonus to pairs whose
    embeddings stand out (paper, 3.4), and each track's embedding is updated with a weight
    that depends on the detection's score (paper, 3.3). The second stage still uses boxes
    only, as in the paper. The final rescue stage of ``ocsort`` follows it. ``update``
    needs ``embeddings=``. See ``docs/reid.md``.

    Args:
        min_score: detections at or below this score are ignored, 0 to 1. From OC-SORT,
            which Deep OC-SORT builds on.
        min_iou: a pair must overlap more than this in the first two stages, at least 0
            and below 1. From OC-SORT.
        direction_weight: how much the direction counts in the first stage, per
            radian, 0 to 10. 0 turns it off. From OC-SORT.
        direction_steps: how many earlier matches a direction spans, 1 to 30. From
            OC-SORT.
        direction_min_shift: a movement shorter than this, in sizes of the track's
            latest box, has no direction, 0 to 100. Ours, not OC-SORT's: 0 gives
            its rule.
        appearance_weight: the constant part of the bonus, 0 to 10. The paper's value
            for its MOT17 and MOT20 settings.
        appearance_boost: the largest gap in cosine that counts for the bonus, 0 to 2.
            The paper's value.
        appearance_keep: the weight of a track's old embedding, 0 to 1. The paper's
            value, 0.95, with the weight then adapted by the score of the detection.
        appearance_refresh_s: seconds a stored appearance stays fresh for selective ReID,
            finite and at least 0. Ours.
        rescue_buffer: each side of both boxes grows by this fraction before the final
            rescue stage, 0 to 100. 0 turns the rescue stage off. Ours, from C-BIoU;
            the 0.5 value is ours.
        rescue_min_iou: a pair must overlap more than this in the rescue stage, at least
            0 and below 1. Ours, 0.2.
        confirm_hits: matches in a row before a track is confirmed, at least 1. Ours, 2.
        max_unseen_s: seconds a lost track is kept. Ours.
        new_track_max_iou: a new track is suppressed if its box overlaps a non-lost track
            more than this, above 0 and at most 1. 1 turns suppression off. Ours, from
            TrackTrack's Track-Aware Initialization; the 0.5 value is ours.
        same_class: only match detections of the track's class. Ours.

    Any unmatched detection above ``min_score`` starts a track.
        geometry: the box geometry, ``"axis_aligned"`` or ``"oriented"``. Ours.
    """
    base = ocsort(
        min_score=min_score,
        min_iou=min_iou,
        direction_weight=direction_weight,
        direction_steps=direction_steps,
        direction_min_shift=direction_min_shift,
        rescue_buffer=rescue_buffer,
        rescue_min_iou=rescue_min_iou,
        confirm_hits=confirm_hits,
        max_unseen_s=max_unseen_s,
        new_track_max_iou=new_track_max_iou,
        same_class=same_class,
        geometry=geometry,
    )
    weight = _number("appearance_weight", appearance_weight, 0.0, 10.0)
    boost = _number("appearance_boost", appearance_boost, 0.0, 2.0)
    keep = _number("appearance_keep", appearance_keep, 0.0, 1.0)
    refresh = _number("appearance_refresh_s", appearance_refresh_s, 0.0)
    first, second, *rest = base.stages
    stages = [
        replace(
            first,
            prefer=[*first.prefer, AppearanceBonus(weight=weight, boost=boost)],
        ),
        second,
        *rest,
    ]
    return replace(
        base,
        stages=stages,
        appearance=AppearanceMemory(keep=keep, by_score=True, refresh_s=refresh),
    )


def hybridsort(
    *,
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
) -> Config:
    """Hybrid-SORT: Yang et al., AAAI 2024.

    The paper is "Hybrid-SORT: Weak Cues Matter for Online Multi-Object Tracking".

    It is ``ocsort`` with the weak-cue association of Hybrid-SORT. Strong detections
    are matched first on the product of `IoU` and `HeightOverlap`, which multiplies in
    the vertical overlap of the boxes; then weak detections are matched on the same
    product against tentative and confirmed tracks (confirmed only when ``confirm_hits``
    is 1; ours); then strong detections left over are matched with the last-seen box, as
    in ``ocsort``, and finally a rescue stage matches tentative and confirmed tracks on
    enlarged boxes. The first two stages also prefer detections whose score is close to
    the track's latest matched score, with `Confidence`. Motion uses a Kalman filter that
    replays missed frames. Confidence and direction are simpler than in the paper.

    With ``appearance=True``, the first stage also prefers pairs whose
    embeddings stand out (Deep OC-SORT, section 3.4), and each track's embedding is
    updated with a weight that depends on the detection's score (Deep OC-SORT, section
    3.3). ``update`` then needs ``embeddings=``. See ``docs/reid.md``.

    Args:
        strong_score: a detection above this score is strong, 0 to 1. Ours.
        weak_score: above this, and not strong, a detection is weak, 0 to
            ``strong_score``. Ours. Equal to ``strong_score``, there is no weak stage.
        new_track_score: an unmatched strong detection above this starts a track,
            ``strong_score`` to 1. Ours.
        min_iou: a pair must have a similarity above this in every stage except the
            rescue stage, at least 0 and below 1. From ``ocsort``.
        weak_min_iou: a pair must have a similarity above this in the weak stage, at
            least 0 and below 1. Ours, 0.5.
        confirm_hits: matches in a row before a track is confirmed, at least 1. Ours, 2;
            ``ocsort`` has no probation.
        max_unseen_s: seconds a lost track is kept. From ``ocsort``.
        new_track_max_iou: a new track is suppressed if its box overlaps a non-lost track
            more than this, above 0 and at most 1. 1 turns suppression off. Ours, from
            TrackTrack's Track-Aware Initialization; the 0.5 value is ours.
        direction_weight: how much the direction counts in the first stage, per radian,
            0 to 10. 0 turns it off. From ``ocsort``.
        direction_steps: how many earlier matches a direction spans, 1 to 30. From
            ``ocsort``.
        confidence_weight: how much a perfect score match adds in the first two stages,
            0 to 1. 0 turns it off. Ours, from Hybrid-SORT's confidence cue.
        rescue_buffer: each side of both boxes grows by this fraction before the final
            rescue stage, 0 to 100. 0 turns the rescue stage off. Ours, from C-BIoU;
            the 0.5 value is ours.
        rescue_min_iou: a pair must overlap more than this in the rescue stage, at least
            0 and below 1. Ours, 0.2.
        same_class: only match detections of the track's class. Ours.
        appearance: prefer pairs with similar embeddings in the first stage, and take
            ``embeddings`` in ``update``. False, the default, uses boxes only, as the
            other ``appearance_`` options then have no effect and must be left alone.
        appearance_weight: the constant part of the appearance bonus, 0 to 10. From
            Deep OC-SORT.
        appearance_boost: the largest gap in cosine that counts for the bonus, 0 to 2.
            From Deep OC-SORT.
        appearance_keep: the weight of a track's old embedding, 0 to 1. From Deep
            OC-SORT, 0.95, with the weight then adapted by the score of the detection.
        appearance_refresh_s: seconds a stored appearance stays fresh for selective ReID,
            finite and at least 0. Ours.
        geometry: the box geometry, ``"axis_aligned"`` or ``"oriented"``. Ours.
    """
    strong = _number("strong_score", strong_score, 0.0, 1.0)
    weak = _number("weak_score", weak_score, 0.0, 1.0)
    _check_order(hybridsort, "weak_score", weak, "strong_score", strong)
    new_track = _number("new_track_score", new_track_score, 0.0, 1.0)
    _check_order(hybridsort, "strong_score", strong, "new_track_score", new_track)
    _check_shared(min_iou, confirm_hits, max_unseen_s, same_class)
    weak_minimum = _number("weak_min_iou", weak_min_iou, 0.0, 1.0, below_high=True)
    max_iou = _number("new_track_max_iou", new_track_max_iou, 0.0, 1.0, above_low=True)
    direction = _number("direction_weight", direction_weight, 0.0, 10.0)
    steps = _count("direction_steps", direction_steps, 30)
    confidence = _number("confidence_weight", confidence_weight, 0.0, 1.0)
    rescue = _number("rescue_buffer", rescue_buffer, 0.0, 100.0)
    rescue_minimum = _number("rescue_min_iou", rescue_min_iou, 0.0, 1.0, below_high=True)
    _instance("appearance", appearance, bool)
    weight = _number("appearance_weight", appearance_weight, 0.0, 10.0)
    boost = _number("appearance_boost", appearance_boost, 0.0, 2.0)
    keep = _number("appearance_keep", appearance_keep, 0.0, 1.0)
    refresh = _number("appearance_refresh_s", appearance_refresh_s, 0.0)
    _check_appearance_options(
        hybridsort,
        appearance,
        appearance_weight=weight,
        appearance_boost=boost,
        appearance_keep=keep,
        appearance_refresh_s=refresh,
    )
    geometry = _geometry("geometry", geometry)
    similarity = IoU() * HeightOverlap()
    prefer: list[Direction | Confidence | AppearanceBonus] = []
    if direction:
        prefer.append(Direction(per_radian=direction, steps=steps))
    if confidence:
        prefer.append(Confidence(weight=confidence))
    if appearance:
        prefer.append(AppearanceBonus(weight=weight, boost=boost))
    stages = [Match(dets="strong", similarity=similarity, min_similarity=min_iou, prefer=prefer)]
    if weak < strong:
        weak_prefer = [Confidence(weight=confidence)] if confidence else []
        stages.append(
            Match(
                dets="weak",
                tracks=_tracks_with_tentative(confirm_hits),
                similarity=similarity,
                min_similarity=weak_minimum,
                prefer=weak_prefer,
            )
        )
    stages.append(
        Match(
            dets="strong",
            similarity=IoU(track_box="last_seen") * HeightOverlap(),
            min_similarity=min_iou,
        )
    )
    if rescue > 0:
        stages.append(
            Match(
                dets="strong",
                tracks=_tracks_with_tentative(confirm_hits),
                similarity=IoU(buffer=rescue) * HeightOverlap(),
                min_similarity=rescue_minimum,
            )
        )
    return Config(
        scores=ScoreLevels(strong=strong, weak=weak, new_track=new_track),
        stages=stages,
        motion=ConstantVelocity(replay_gaps=True),
        lifecycle=Lifecycle(
            confirm_hits=confirm_hits, max_unseen_s=max_unseen_s, new_track_max_iou=max_iou
        ),
        same_class=same_class,
        appearance=(
            AppearanceMemory(keep=keep, by_score=True, refresh_s=refresh)
            if appearance
            else AppearanceMemory()
        ),
        geometry=geometry,
    )


def tracktrack(
    *,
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
) -> Config:
    """Based on TrackTrack: Shim et al., CVPR 2025.

    The paper is "Focusing on Tracks for Online Multi-Object Tracking".

    Association is staged by track state, where the paper matches jointly (ours): confirmed
    tracks match strong detections first, then weak ones, and the strong detections still
    left over are offered to lost and tentative tracks. Every stage uses the product of
    `IoU` and `HeightOverlap` (HMIoU) with a constant-velocity Kalman filter. When a track
    is started from an unmatched strong detection, Track-Aware Initialization suppresses the
    detection if its box overlaps any non-lost track more than ``new_track_max_iou``;
    candidates are considered from highest score down, so a new track also suppresses
    lower-score duplicates in the same frame.

    With ``appearance=True``, the confirmed-track and leftover stages also prefer
    pairs whose embeddings are similar (BoT-SORT's floor), and ``update`` then needs
    ``embeddings=``. Only strong detections update a track's embedding.

    Args:
        strong_score: a detection above this score is strong, 0 to 1. Ours.
        weak_score: above this, and not strong, a detection is weak, 0 to
            ``strong_score``. Ours. Equal to ``strong_score``, there is no weak stage.
        new_track_score: an unmatched strong detection above this starts a track,
            ``strong_score`` to 1. Ours.
        min_iou: a pair must have a similarity above this in every stage, at least 0
            and below 1. Ours.
        confirm_hits: matches in a row before a track is confirmed, at least 1. Ours.
        max_unseen_s: seconds a lost track is kept. Ours.
        new_track_max_iou: a new track is suppressed if its box overlaps a non-lost
            track more than this, above 0 and at most 1. 1 turns suppression off.
        same_class: only match detections of the track's class. Ours.
        appearance: prefer pairs with similar embeddings in the confirmed and leftover
            stages, and take ``embeddings`` in ``update``. False, the default, uses
            boxes only, as the other ``appearance_`` options then have no effect and
            must be left alone.
        appearance_distance: the cosine distance below which the floor applies, 0 to 2.
            From BoT-SORT (Eq. 12).
        appearance_min_iou: the similarity before fading above which the floor applies,
            0 to 1. From BoT-SORT (Eq. 13).
        appearance_keep: the weight of a track's old embedding against a new one, 0 to
            1. From BoT-SORT, 0.9. Only strong detections change it.
        appearance_refresh_s: seconds a stored appearance stays fresh for selective ReID,
            finite and at least 0. Ours.
        geometry: the box geometry, ``"axis_aligned"`` or ``"oriented"``. Ours.
    """
    strong = _number("strong_score", strong_score, 0.0, 1.0)
    weak = _number("weak_score", weak_score, 0.0, 1.0)
    _check_order(tracktrack, "weak_score", weak, "strong_score", strong)
    new_track = _number("new_track_score", new_track_score, 0.0, 1.0)
    _check_order(tracktrack, "strong_score", strong, "new_track_score", new_track)
    _check_shared(min_iou, confirm_hits, max_unseen_s, same_class)
    max_iou = _number("new_track_max_iou", new_track_max_iou, 0.0, 1.0, above_low=True)
    _instance("appearance", appearance, bool)
    distance = _number("appearance_distance", appearance_distance, 0.0, 2.0)
    floor_iou = _number("appearance_min_iou", appearance_min_iou, 0.0, 1.0, below_high=True)
    keep = _number("appearance_keep", appearance_keep, 0.0, 1.0)
    refresh = _number("appearance_refresh_s", appearance_refresh_s, 0.0)
    _check_appearance_options(
        tracktrack,
        appearance,
        appearance_distance=distance,
        appearance_min_iou=floor_iou,
        appearance_keep=keep,
        appearance_refresh_s=refresh,
    )
    geometry = _geometry("geometry", geometry)
    similarity = IoU() * HeightOverlap()
    prefer = [AppearanceFloor(max_distance=distance, min_iou=floor_iou)] if appearance else []
    stages = [
        Match(
            dets="strong",
            tracks=("confirmed",),
            similarity=similarity,
            min_similarity=min_iou,
            prefer=prefer,
        )
    ]
    if weak < strong:
        stages.append(
            Match(
                dets="weak",
                tracks=("confirmed",),
                similarity=similarity,
                min_similarity=min_iou,
            )
        )
    leftover: list[TrackState] = []
    if confirm_hits > 1:
        leftover.append("tentative")
    if max_unseen_s > 0:
        leftover.append("lost")
    if leftover:
        stages.append(
            Match(
                dets="strong",
                tracks=tuple(leftover),
                similarity=similarity,
                min_similarity=min_iou,
                prefer=prefer,
            )
        )
    return Config(
        scores=ScoreLevels(strong=strong, weak=weak, new_track=new_track),
        stages=stages,
        motion=ConstantVelocity(),
        lifecycle=Lifecycle(
            confirm_hits=confirm_hits,
            max_unseen_s=max_unseen_s,
            new_track_max_iou=max_iou,
        ),
        same_class=same_class,
        appearance=(
            AppearanceMemory(keep=keep, refresh_s=refresh) if appearance else AppearanceMemory()
        ),
        geometry=geometry,
    )


def cbiou(
    *,
    min_score: float = 0.6,
    buffers: tuple[float, float] = (0.3, 0.5),
    min_iou: float = 0.3,
    motion_steps: int = 5,
    confirm_hits: int = 1,
    max_unseen_s: float = 1.0,
    same_class: bool = True,
    geometry: Geometry = "axis_aligned",
) -> Config:
    """C-BIoU: Yang et al., WACV 2023.

    The paper is "Hard to Track Objects with Irregular Motions and Similar Appearances?
    Make It Easier by Buffering the Matching Space".

    Two matching stages on IoU of enlarged boxes, first by a little, then by more.
    Tracks move at the average speed of their latest matches.

    Args:
        min_score: detections at or below this score are ignored, 0 to 1. Ours.
        buffers: how much each side of the boxes grows in the first and the second
            stage, as a fraction of the box's width or height: two numbers from 0 to
            100, the small one first. The paper's example values (its Fig. 4), which it
            tunes per dataset.
        min_iou: a pair of enlarged boxes must overlap more than this, at least 0 and
            below 1. Ours.
        motion_steps: how many of the latest matches the speed is averaged over, 1 to
            30. The paper uses 2 to 5.
        confirm_hits: matches in a row before a track is confirmed, at least 1. 1, no
            probation, is ours: the paper names none.
        max_unseen_s: seconds a lost track is kept. Ours.
        same_class: only match detections of the track's class. Ours.

    Any unmatched detection above ``min_score`` starts a track.
        geometry: the box geometry, ``"axis_aligned"`` or ``"oriented"``. Ours.
    """
    _number("min_score", min_score, 0.0, 1.0)
    sizes = _sequence("buffers", buffers)
    if len(sizes) != 2:
        raise ConfigError(f"buffers must hold two numbers, small then large, got {buffers!r}")
    small, large = (_number(f"buffers[{i}]", size, 0.0, 100.0) for i, size in enumerate(sizes))
    if small > large:
        raise ConfigError(f"buffers must hold the small number first, got {buffers!r}")
    _check_shared(min_iou, confirm_hits, max_unseen_s, same_class)
    steps = _count("motion_steps", motion_steps, 30)
    geometry = _geometry("geometry", geometry)
    return Config(
        scores=ScoreLevels(strong=min_score, weak=min_score),
        stages=[
            Match(similarity=IoU(buffer=buffer), min_similarity=min_iou)
            for buffer in (small, large)
        ],
        motion=AverageVelocity(steps=steps),
        lifecycle=Lifecycle(confirm_hits=confirm_hits, max_unseen_s=max_unseen_s),
        same_class=same_class,
        geometry=geometry,
    )


def sfsort(
    *,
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
) -> Config:
    """SFSORT: Morsali et al., 2024.

    The paper is "SFSORT: Scene Features-based Simple Online Real-Time Tracker".

    No motion model. Strong detections are matched on `BBSI`, then weak ones on IoU
    to the tracks left over. With ``edge_margin`` above 0, as by default, `Tracker`
    needs ``image_size``.

    Args:
        strong_score: a detection above this score is strong, 0 to 1. From the paper.
        weak_score: above this, and not strong, a detection is weak, 0 to
            ``strong_score``. From the paper. Equal to ``strong_score``, there is no
            second stage.
        new_track_score: an unmatched strong detection above this starts a track, 0 to
            1, and never below the strong level in use. From the paper.
        min_similarity: a pair must have a `BBSI` above this in the first stage, at
            least 1/3 and below 1. From the paper.
        min_iou: a pair must overlap more than this in the second stage, at least 0
            and below 1. From the paper.
        adapt_to_crowd: for every tenfold increase in the number of objects, lower
            ``strong_score`` by 0.10 and raise ``new_track_score`` by 0.10 and
            ``min_similarity`` by 0.05. From the paper. False keeps all three fixed,
            and raises ``new_track_score`` to ``strong_score`` if it is below it.
        confirm_hits: matches in a row before a track is confirmed, at least 1. 1, no
            probation, is from the paper.
        max_unseen_s: seconds a lost track is kept. From the paper.
        edge_margin: the outer part of the image, as a fraction of its width or height,
            at least 0 and below 0.5, where ``edge_unseen_s`` applies. From the paper.
        edge_unseen_s: seconds a track lost near the edge is kept. From the paper.
        same_class: only match detections of the track's class. Ours.
        geometry: the box geometry, ``"axis_aligned"`` or ``"oriented"``. Ours.
    """
    strong = _number("strong_score", strong_score, 0.0, 1.0)
    weak = _number("weak_score", weak_score, 0.0, 1.0)
    _check_order(sfsort, "weak_score", weak, "strong_score", strong)
    new_track = _number("new_track_score", new_track_score, 0.0, 1.0)
    _instance("adapt_to_crowd", adapt_to_crowd, bool)
    if not adapt_to_crowd:
        # As with adapt_to_crowd, the level in use is never below the strong one.
        new_track = max(new_track, strong)
    minimum = _number("min_similarity", min_similarity, 0.0, 1.0, below_high=True)
    if minimum < 1 / 3:
        raise ConfigError(f"min_similarity must be at least 1/3, got {minimum}")
    _check_shared(min_iou, confirm_hits, max_unseen_s, same_class)
    _number("edge_margin", edge_margin, 0.0, 0.5, below_high=True)
    _number("edge_unseen_s", edge_unseen_s, 0.0)
    geometry = _geometry("geometry", geometry)
    scores = ScoreLevels(
        strong=strong,
        weak=weak,
        new_track=new_track,
        strong_per_tenfold=-0.1 if adapt_to_crowd else 0.0,
        new_track_per_tenfold=0.1 if adapt_to_crowd else 0.0,
    )
    stages = [
        Match(
            similarity=BBSI(),
            min_similarity=minimum,
            min_similarity_per_tenfold=0.05 if adapt_to_crowd else 0.0,
        )
    ]
    if weak < strong:
        stages.append(Match(dets="weak", min_similarity=min_iou))
    return Config(
        scores=scores,
        stages=stages,
        motion=Stationary(),
        lifecycle=Lifecycle(
            confirm_hits=confirm_hits,
            max_unseen_s=max_unseen_s,
            edge_margin=edge_margin,
            edge_unseen_s=edge_unseen_s,
        ),
        same_class=same_class,
        geometry=geometry,
    )


# The names `Tracker` accepts.
PRESETS: dict[str, Callable[..., Config]] = {
    "boosttrack": boosttrack,
    "botsort": botsort,
    "bytetrack": bytetrack,
    "cbiou": cbiou,
    "deepocsort": deepocsort,
    "hybridsort": hybridsort,
    "ocsort": ocsort,
    "sfsort": sfsort,
    "sort": sort,
    "tracktrack": tracktrack,
    "tracky": tracky,
}
