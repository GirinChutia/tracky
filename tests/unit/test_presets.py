"""The presets, and the `Tracker` overloads that repeat their options."""

import inspect
from functools import partial
from typing import Literal, get_args, get_overloads

import pytest

import tracky
from tracky import (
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
    HeightOverlap,
    IoU,
    Lifecycle,
    Mahalanobis,
    Match,
    ScoreLevels,
    Shape,
    Stationary,
    Tracker,
    presets,
)

SHARED = ["config", "fps", "invalid", "on_bad_time", "include", "image_size"]


def test_sort() -> None:
    assert presets.sort() == Config(
        scores=ScoreLevels(strong=0.5, weak=0.5, new_track=0.5),
        stages=[Match(dets="strong", min_similarity=0.3)],
        lifecycle=Lifecycle(confirm_hits=2, max_unseen_s=0.0),
        same_class=True,
    )


def test_boosttrack() -> None:
    assert presets.boosttrack() == Config(
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.7),
        stages=[
            Match(
                dets="any",
                similarity=IoU(buffer=0.15),
                min_similarity=0.25,
                prefer=[Shape(weight=0.25), Mahalanobis(weight=0.25)],
            )
        ],
        motion=ConstantVelocity(),
        lifecycle=Lifecycle(confirm_hits=3, max_unseen_s=1.0),
        same_class=True,
    )
    assert presets.boosttrack() == presets.boosttrack(appearance=False)
    assert presets.boosttrack().appearance == AppearanceMemory()
    with_appearance = presets.boosttrack(appearance=True)
    assert with_appearance.stages[0].prefer == (
        Shape(weight=0.25),
        Mahalanobis(weight=0.25),
        AppearanceBonus(weight=0.75, boost=0.5),
    )
    assert with_appearance.appearance == AppearanceMemory(keep=0.95, by_score=True)


def test_boosttrack_options() -> None:
    config = presets.boosttrack(
        strong_score=0.7,
        weak_score=0.2,
        new_track_score=0.8,
        min_iou=0.2,
        buffer=0.3,
        confirm_hits=2,
        max_unseen_s=2,
        shape_weight=1.0,
        mahalanobis_weight=2.0,
        same_class=False,
    )
    assert config.scores == ScoreLevels(strong=0.7, weak=0.2, new_track=0.8)
    stage = config.stages[0]
    assert stage.dets == "any"
    assert stage.similarity == IoU(buffer=0.3)
    assert stage.min_similarity == 0.2
    assert stage.prefer == (Shape(weight=1.0), Mahalanobis(weight=2.0))
    assert config.motion == ConstantVelocity()
    assert config.lifecycle == Lifecycle(confirm_hits=2, max_unseen_s=2)
    assert config.same_class is False
    # Each preference can be turned off.
    plain = presets.boosttrack(shape_weight=0, mahalanobis_weight=0)
    assert plain.stages[0].prefer == ()
    only_shape = presets.boosttrack(shape_weight=0.5, mahalanobis_weight=0)
    assert only_shape.stages[0].prefer == (Shape(weight=0.5),)
    only_motion = presets.boosttrack(shape_weight=0, mahalanobis_weight=0.5)
    assert only_motion.stages[0].prefer == (Mahalanobis(weight=0.5),)


def test_boosttrack_appearance_options_need_appearance() -> None:
    for name, value in [
        ("appearance_weight", 0.5),
        ("appearance_boost", 0.25),
        ("appearance_keep", 0.5),
    ]:
        with pytest.raises(
            ConfigError, match=rf"{name} \({value}\) needs boosttrack\(appearance=True\)"
        ):
            presets.boosttrack(**{name: value})


def test_botsort() -> None:
    assert presets.botsort() == Config(
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.7),
        stages=[
            Match(dets="strong", min_similarity=0.2),
            Match(dets="weak", tracks=("tentative", "confirmed"), min_similarity=0.5),
        ],
        lifecycle=Lifecycle(confirm_hits=2, max_unseen_s=1.0, new_track_max_iou=0.5),
        same_class=True,
    )


def test_botsort_without_a_camera_is_bytetrack_with_a_higher_bar() -> None:
    # The only difference is the level above which an unmatched detection starts a track.
    assert presets.botsort() == presets.bytetrack(new_track_score=0.7)
    assert presets.botsort().scores.new_track != presets.bytetrack().scores.new_track


def test_bytetrack() -> None:
    assert presets.bytetrack() == Config(
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.6),
        stages=[
            Match(dets="strong", min_similarity=0.2),
            Match(dets="weak", tracks=("tentative", "confirmed"), min_similarity=0.5),
        ],
        lifecycle=Lifecycle(confirm_hits=2, max_unseen_s=1.0, new_track_max_iou=0.5),
        same_class=True,
    )


def test_tracky() -> None:
    similarity = IoU() * HeightOverlap()
    assert presets.tracky() == Config(
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.7),
        stages=[
            Match(
                dets="strong",
                tracks=("confirmed", "lost"),
                similarity=similarity,
                min_similarity=0.2,
            ),
            Match(
                dets="weak",
                tracks=("confirmed",),
                similarity=similarity,
                min_similarity=0.5,
            ),
            Match(
                dets="strong",
                tracks=("tentative",),
                similarity=similarity,
                min_similarity=0.3,
            ),
            Match(
                dets="strong",
                tracks=("tentative", "confirmed"),
                similarity=IoU(buffer=0.5) * HeightOverlap(),
                min_similarity=0.2,
            ),
            Match(
                dets="strong",
                tracks=("reentry",),
                similarity=IoU(buffer=0.3, track_box="last_seen") * HeightOverlap(),
                min_similarity=0.05,
            ),
        ],
        motion=ConstantVelocity(
            position_noise=0.25,
            noise_by_score=True,
            noise_score_scale=2.5,
            noise_score_floor=0.25,
            freeze_lost_size=True,
        ),
        lifecycle=Lifecycle(
            confirm_hits=2,
            max_unseen_s=1.5,
            new_track_max_iou=0.5,
            reentry_unseen_s=8.0,
            reentry_margin=0.0,
            reentry_min_pan=0.35,
            reentry_pan_tau_s=3.0,
        ),
        same_class=True,
    )


def test_tracky_options() -> None:
    config = presets.tracky(
        strong_score=0.7,
        weak_score=0.2,
        new_track_score=0.8,
        min_iou=0.25,
        weak_min_iou=0.4,
        tentative_min_iou=0.35,
        rescue_buffer=0.3,
        confirm_hits=3,
        max_unseen_s=2.0,
        new_track_max_iou=0.4,
        fade_s=1.0,
        fade_to=0.2,
        reentry_unseen_s=4.0,
        reentry_margin=0.05,
        reentry_min_pan=0.4,
        reentry_pan_tau_s=2.0,
        same_class=False,
        appearance=True,
        appearance_distance=0.1,
        appearance_min_iou=0.4,
        appearance_keep=0.5,
        appearance_refresh_s=0.5,
        reid=True,
        reid_min_similarity=0.8,
    )
    assert config.scores == ScoreLevels(strong=0.7, weak=0.2, new_track=0.8)
    assert [stage.tracks for stage in config.stages] == [
        ("confirmed", "lost"),
        ("confirmed",),
        ("tentative",),
        ("tentative", "confirmed"),
        ("reentry",),
        ("lost",),
    ]
    assert [stage.min_similarity for stage in config.stages] == [
        0.25,
        0.4,
        0.35,
        0.25,
        0.05,
        0.8,
    ]
    floor = AppearanceFloor(max_distance=0.1, min_iou=0.4)
    assert config.stages[0].prefer == (floor,)
    assert config.stages[1].prefer == ()
    assert config.stages[2].prefer == (floor,)
    assert config.stages[3].similarity == IoU(buffer=0.3) * HeightOverlap()
    assert config.stages[4].similarity == IoU(buffer=0.3, track_box="last_seen") * HeightOverlap()
    assert config.stages[5].similarity == Appearance()
    assert config.motion == ConstantVelocity(
        position_noise=0.25,
        noise_by_score=True,
        noise_score_scale=2.5,
        noise_score_floor=0.25,
        freeze_lost_size=True,
    )
    assert config.lifecycle == Lifecycle(
        confirm_hits=3,
        max_unseen_s=2.0,
        new_track_max_iou=0.4,
        fade_s=1.0,
        fade_to=0.2,
        reentry_unseen_s=4.0,
        reentry_margin=0.05,
        reentry_min_pan=0.4,
        reentry_pan_tau_s=2.0,
    )
    assert config.same_class is False
    assert config.appearance == AppearanceMemory(keep=0.5, refresh_s=0.5)


def test_tracky_stages_follow_the_lifecycle() -> None:
    # No rescue stage when rescue_buffer is 0.
    no_rescue = presets.tracky(rescue_buffer=0)
    assert len(no_rescue.stages) == 4
    assert no_rescue.stages[-1].tracks == ("reentry",)
    # No tentative stage when confirm_hits is 1, and the rescue stage takes only confirmed tracks.
    no_tentative = presets.tracky(confirm_hits=1)
    assert len(no_tentative.stages) == 4
    assert no_tentative.stages[2].tracks == ("confirmed",)
    assert no_tentative.stages[3].tracks == ("reentry",)
    # With max_unseen_s 0 there are no lost tracks to match in the first stage.
    assert presets.tracky(max_unseen_s=0).stages[0].tracks == ("confirmed",)
    # Without weak detections there is no weak stage.
    assert [stage.dets for stage in presets.tracky(weak_score=0.6).stages] == [
        "strong",
        "strong",
        "strong",
        "strong",
    ]
    # Reentry off removes its stage.
    assert len(presets.tracky(reentry_unseen_s=0).stages) == 4
    assert all(stage.tracks != ("reentry",) for stage in presets.tracky(reentry_unseen_s=0).stages)


def test_tracky_reentry_options_are_validated() -> None:
    with pytest.raises(ConfigError, match="reentry_unseen_s must be at least 0"):
        presets.tracky(reentry_unseen_s=-1.0)
    with pytest.raises(ConfigError, match=r"reentry_margin must be at least 0 and below 0\.5"):
        presets.tracky(reentry_margin=0.5)
    with pytest.raises(ConfigError, match="reentry_min_pan must be at least 0"):
        presets.tracky(reentry_min_pan=-0.1)
    with pytest.raises(ConfigError, match="reentry_pan_tau_s must be above 0"):
        presets.tracky(reentry_pan_tau_s=0.0)


def test_ocsort() -> None:
    assert presets.ocsort() == Config(
        scores=ScoreLevels(strong=0.6, weak=0.6),
        stages=[
            Match(min_similarity=0.3, prefer=[Direction(per_radian=0.2, steps=3, min_shift=1.0)]),
            Match(similarity=IoU(track_box="last_seen"), min_similarity=0.3),
            Match(
                dets="strong",
                tracks=("tentative", "confirmed"),
                similarity=IoU(buffer=0.5),
                min_similarity=0.2,
            ),
        ],
        motion=ConstantVelocity(replay_gaps=True),
        lifecycle=Lifecycle(confirm_hits=2, max_unseen_s=1.0, new_track_max_iou=0.5),
    )


def test_hybridsort() -> None:
    similarity = IoU() * HeightOverlap()
    assert presets.hybridsort() == Config(
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.7),
        stages=[
            Match(
                dets="strong",
                similarity=similarity,
                min_similarity=0.3,
                prefer=[
                    Direction(per_radian=0.2, steps=3, min_shift=1.0),
                    Confidence(weight=0.2),
                ],
            ),
            Match(
                dets="weak",
                tracks=("tentative", "confirmed"),
                similarity=similarity,
                min_similarity=0.5,
                prefer=[Confidence(weight=0.2)],
            ),
            Match(
                dets="strong",
                similarity=IoU(track_box="last_seen") * HeightOverlap(),
                min_similarity=0.3,
            ),
            Match(
                dets="strong",
                tracks=("tentative", "confirmed"),
                similarity=IoU(buffer=0.5) * HeightOverlap(),
                min_similarity=0.2,
            ),
        ],
        motion=ConstantVelocity(replay_gaps=True),
        lifecycle=Lifecycle(confirm_hits=2, max_unseen_s=1.0, new_track_max_iou=0.5),
        same_class=True,
    )
    assert presets.hybridsort() == presets.hybridsort(appearance=False)
    assert presets.hybridsort().appearance == AppearanceMemory()
    with_appearance = presets.hybridsort(appearance=True)
    assert with_appearance.stages[0].prefer[-1] == AppearanceBonus(weight=0.75, boost=0.5)
    assert with_appearance.stages[1] == presets.hybridsort().stages[1]
    assert with_appearance.appearance == AppearanceMemory(keep=0.95, by_score=True)


def test_hybridsort_options() -> None:
    config = presets.hybridsort(
        strong_score=0.7,
        weak_score=0.2,
        new_track_score=0.8,
        min_iou=0.2,
        weak_min_iou=0.4,
        confirm_hits=3,
        max_unseen_s=2,
        new_track_max_iou=0.4,
        direction_weight=1,
        direction_steps=4,
        confidence_weight=0.5,
        rescue_buffer=0.4,
        rescue_min_iou=0.25,
        same_class=False,
    )
    assert config.scores == ScoreLevels(strong=0.7, weak=0.2, new_track=0.8)
    assert [s.min_similarity for s in config.stages] == [0.2, 0.4, 0.2, 0.25]
    assert [s.tracks for s in config.stages] == [
        ("tentative", "confirmed", "lost", "reentry"),
        ("tentative", "confirmed"),
        ("tentative", "confirmed", "lost", "reentry"),
        ("tentative", "confirmed"),
    ]
    assert config.stages[0].prefer == (
        Direction(per_radian=1, steps=4, min_shift=1.0),
        Confidence(weight=0.5),
    )
    assert config.stages[1].prefer == (Confidence(weight=0.5),)
    assert config.stages[3].similarity == IoU(buffer=0.4) * HeightOverlap()
    assert config.motion == ConstantVelocity(replay_gaps=True)
    assert config.lifecycle == Lifecycle(confirm_hits=3, max_unseen_s=2, new_track_max_iou=0.4)
    assert config.same_class is False
    # Each preference can be turned off, and without weak detections there is no weak stage.
    plain = presets.hybridsort(direction_weight=0, confidence_weight=0)
    assert plain.stages[0].prefer == ()
    assert plain.stages[1].prefer == ()
    assert len(presets.hybridsort(weak_score=0.6).stages) == 3
    assert len(presets.hybridsort(rescue_buffer=0).stages) == 3


def test_hybridsort_appearance_options_need_appearance() -> None:
    for name, value in [
        ("appearance_weight", 0.5),
        ("appearance_boost", 0.25),
        ("appearance_keep", 0.5),
    ]:
        with pytest.raises(
            ConfigError, match=rf"{name} \({value}\) needs hybridsort\(appearance=True\)"
        ):
            presets.hybridsort(**{name: value})


def test_tracktrack() -> None:
    similarity = IoU() * HeightOverlap()
    assert presets.tracktrack() == Config(
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.7),
        stages=[
            Match(
                dets="strong",
                tracks=("confirmed",),
                similarity=similarity,
                min_similarity=0.2,
            ),
            Match(
                dets="weak",
                tracks=("confirmed",),
                similarity=similarity,
                min_similarity=0.2,
            ),
            Match(
                dets="strong",
                tracks=("lost", "tentative"),
                similarity=similarity,
                min_similarity=0.2,
            ),
        ],
        motion=ConstantVelocity(),
        lifecycle=Lifecycle(confirm_hits=2, max_unseen_s=1.0, new_track_max_iou=0.5),
        same_class=True,
    )
    assert presets.tracktrack() == presets.tracktrack(appearance=False)
    assert presets.tracktrack().appearance == AppearanceMemory()
    with_appearance = presets.tracktrack(appearance=True)
    floor = AppearanceFloor(max_distance=0.25, min_iou=0.5)
    assert with_appearance.stages[0].prefer == (floor,)
    assert with_appearance.stages[1].prefer == ()
    assert with_appearance.stages[2].prefer == (floor,)
    assert with_appearance.appearance == AppearanceMemory(keep=0.9)


def test_tracktrack_options() -> None:
    config = presets.tracktrack(
        strong_score=0.7,
        weak_score=0.2,
        new_track_score=0.8,
        min_iou=0.3,
        confirm_hits=3,
        max_unseen_s=2.0,
        new_track_max_iou=0.4,
        same_class=False,
        appearance=True,
        appearance_distance=0.1,
        appearance_min_iou=0.4,
        appearance_keep=0.5,
    )
    assert config.scores == ScoreLevels(strong=0.7, weak=0.2, new_track=0.8)
    assert [stage.min_similarity for stage in config.stages] == [0.3, 0.3, 0.3]
    assert [stage.tracks for stage in config.stages] == [
        ("confirmed",),
        ("confirmed",),
        ("tentative", "lost"),
    ]
    floor = AppearanceFloor(max_distance=0.1, min_iou=0.4)
    assert config.stages[0].prefer == (floor,)
    assert config.stages[1].prefer == ()
    assert config.stages[2].prefer == (floor,)
    assert config.motion == ConstantVelocity()
    assert config.lifecycle == Lifecycle(confirm_hits=3, max_unseen_s=2.0, new_track_max_iou=0.4)
    assert config.same_class is False
    assert config.appearance == AppearanceMemory(keep=0.5)
    assert presets.tracktrack(new_track_max_iou=1).lifecycle.new_track_max_iou == 1.0


def test_tracktrack_lifecycle_sets_the_stages_it_can_reach() -> None:
    # With max_unseen_s 0 lost tracks never exist, so the leftover stage takes only
    # tentative tracks. With confirm_hits 1 tentative tracks never exist either.
    no_lost = presets.tracktrack(max_unseen_s=0)
    assert len(no_lost.stages) == 3
    assert no_lost.stages[2].tracks == ("tentative",)
    no_leftover = presets.tracktrack(confirm_hits=1, max_unseen_s=0)
    assert len(no_leftover.stages) == 2
    assert all(stage.tracks == ("confirmed",) for stage in no_leftover.stages)
    no_tentative = presets.tracktrack(confirm_hits=1)
    assert no_tentative.stages[2].tracks == ("lost",)
    # Without weak detections there is no weak stage.
    no_weak = presets.tracktrack(weak_score=0.6)
    assert [stage.dets for stage in no_weak.stages] == ["strong", "strong"]


def test_tracktrack_appearance_options_need_appearance() -> None:
    for name, value in [
        ("appearance_distance", 0.1),
        ("appearance_min_iou", 0.3),
        ("appearance_keep", 0.5),
    ]:
        with pytest.raises(
            ConfigError, match=rf"{name} \({value}\) needs tracktrack\(appearance=True\)"
        ):
            presets.tracktrack(**{name: value})


def test_cbiou() -> None:
    assert presets.cbiou() == Config(
        scores=ScoreLevels(strong=0.6, weak=0.6),
        stages=[
            Match(similarity=IoU(0.3), min_similarity=0.3),
            Match(similarity=IoU(0.5), min_similarity=0.3),
        ],
        motion=AverageVelocity(steps=5),
        lifecycle=Lifecycle(confirm_hits=1, max_unseen_s=1.0),
    )


def test_sfsort() -> None:
    assert presets.sfsort() == Config(
        scores=ScoreLevels(
            strong=0.82,
            weak=0.3,
            new_track=0.7,
            strong_per_tenfold=-0.1,
            new_track_per_tenfold=0.1,
        ),
        stages=[
            Match(similarity=BBSI(), min_similarity=0.5, min_similarity_per_tenfold=0.05),
            Match(dets="weak", min_similarity=0.9),
        ],
        motion=Stationary(),
        lifecycle=Lifecycle(max_unseen_s=1.0, edge_margin=0.1, edge_unseen_s=0.7),
    )


def test_botsort_options() -> None:
    config = presets.botsort(
        strong_score=0.5,
        weak_score=0.2,
        new_track_score=0.8,
        min_iou=0.3,
        weak_min_iou=0.4,
        confirm_hits=2,
        max_unseen_s=2,
        new_track_max_iou=0.4,
        same_class=False,
    )
    assert config.scores == ScoreLevels(strong=0.5, weak=0.2, new_track=0.8)
    assert [s.min_similarity for s in config.stages] == [0.3, 0.4]
    assert config.stages[1].tracks == ("tentative", "confirmed")
    assert config.lifecycle == Lifecycle(confirm_hits=2, max_unseen_s=2, new_track_max_iou=0.4)
    assert config.same_class is False
    assert len(presets.botsort(weak_score=0.6).stages) == 1


def test_ocsort_options() -> None:
    config = presets.ocsort(
        min_score=0.5,
        min_iou=0.2,
        direction_weight=1,
        direction_steps=4,
        direction_min_shift=0.5,
        rescue_buffer=0.4,
        rescue_min_iou=0.25,
        confirm_hits=3,
        max_unseen_s=2,
        new_track_max_iou=0.4,
        same_class=False,
    )
    assert config.scores == ScoreLevels(strong=0.5, weak=0.5)
    assert [s.min_similarity for s in config.stages] == [0.2, 0.2, 0.25]
    assert config.stages[0].prefer == (Direction(per_radian=1, steps=4, min_shift=0.5),)
    assert presets.ocsort(direction_min_shift=0).stages[0].prefer[0].min_shift == 0.0
    assert config.stages[2] == Match(
        dets="strong",
        tracks=("tentative", "confirmed"),
        similarity=IoU(buffer=0.4),
        min_similarity=0.25,
    )
    assert config.lifecycle == Lifecycle(confirm_hits=3, max_unseen_s=2, new_track_max_iou=0.4)
    assert config.same_class is False
    assert presets.ocsort(direction_weight=0).stages[0].prefer == ()
    assert len(presets.ocsort(rescue_buffer=0).stages) == 2
    assert len(presets.ocsort(confirm_hits=1).stages) == 3
    assert presets.ocsort(confirm_hits=1).stages[2].tracks == ("confirmed",)


def test_cbiou_options() -> None:
    config = presets.cbiou(
        min_score=0.5,
        buffers=[0.1, 0.1],  # type: ignore[arg-type]
        min_iou=0.2,
        motion_steps=2,
        confirm_hits=3,
        max_unseen_s=2,
        same_class=False,
    )
    assert config.scores == ScoreLevels(strong=0.5, weak=0.5)
    assert [s.similarity for s in config.stages] == [IoU(0.1), IoU(0.1)]
    assert [s.min_similarity for s in config.stages] == [0.2, 0.2]
    assert config.motion == AverageVelocity(steps=2)
    assert config.lifecycle == Lifecycle(confirm_hits=3, max_unseen_s=2)
    assert config.same_class is False


def test_sfsort_options() -> None:
    config = presets.sfsort(
        strong_score=0.8,
        weak_score=0.2,
        new_track_score=0.9,
        min_similarity=0.4,
        min_iou=0.5,
        adapt_to_crowd=False,
        confirm_hits=3,
        max_unseen_s=2,
        edge_margin=0.2,
        edge_unseen_s=0.5,
        same_class=False,
    )
    assert config.scores == ScoreLevels(strong=0.8, weak=0.2, new_track=0.9)
    assert [s.min_similarity for s in config.stages] == [0.4, 0.5]
    assert [s.min_similarity_per_tenfold for s in config.stages] == [0.0, 0.0]
    assert config.lifecycle == Lifecycle(
        confirm_hits=3, max_unseen_s=2, edge_margin=0.2, edge_unseen_s=0.5
    )
    assert config.same_class is False


def test_sfsort_without_weak_level_has_one_stage() -> None:
    assert len(presets.sfsort(weak_score=0.82).stages) == 1


def test_sfsort_without_crowd_adaptation_raises_a_low_new_track_score() -> None:
    # The default new track score, 0.7, is below the strong one, 0.82, so it is raised.
    assert presets.sfsort(adapt_to_crowd=False).scores.new_track == 0.82
    Tracker("sfsort", adapt_to_crowd=False, image_size=(640, 480))


def test_sort_options() -> None:
    config = presets.sort(
        min_score=0.7, min_iou=0.1, confirm_hits=3, max_unseen_s=2, same_class=False
    )
    assert config.scores == ScoreLevels(strong=0.7, weak=0.7, new_track=0.7)
    assert config.stages == (Match(min_similarity=0.1),)
    assert config.lifecycle == Lifecycle(confirm_hits=3, max_unseen_s=2)
    assert config.same_class is False


def test_bytetrack_options() -> None:
    config = presets.bytetrack(
        strong_score=0.7,
        weak_score=0.2,
        new_track_score=0.8,
        min_iou=0.4,
        weak_min_iou=0.3,
        confirm_hits=3,
        max_unseen_s=2,
        new_track_max_iou=0.4,
        same_class=False,
    )
    assert config.scores == ScoreLevels(strong=0.7, weak=0.2, new_track=0.8)
    assert [s.min_similarity for s in config.stages] == [0.4, 0.3]
    assert config.stages[1].tracks == ("tentative", "confirmed")
    assert config.lifecycle == Lifecycle(confirm_hits=3, max_unseen_s=2, new_track_max_iou=0.4)
    assert config.same_class is False


def test_bytetrack_without_weak_level_has_one_stage() -> None:
    assert len(presets.bytetrack(weak_score=0.6).stages) == 1


@pytest.mark.parametrize("preset", list(presets.PRESETS.values()))
def test_options_are_keyword_only(preset: object) -> None:
    parameters = inspect.signature(preset).parameters.values()  # type: ignore[arg-type]
    assert all(p.kind is p.KEYWORD_ONLY for p in parameters)


def test_overloads_match_the_presets() -> None:
    overloads = [inspect.signature(f) for f in get_overloads(Tracker.__init__)]
    by_name = {
        get_args(annotation)[0]: signature
        for signature in overloads
        if (annotation := signature.parameters["config"].annotation)
        in [Literal[name] for name in presets.PRESETS]
    }
    assert set(by_name) == set(presets.PRESETS)
    implementation = inspect.signature(Tracker.__init__).parameters
    for signature in overloads:
        for name in SHARED[1:]:
            assert signature.parameters[name].default == implementation[name].default

    for name, preset in presets.PRESETS.items():
        declared = [
            (p.name, p.kind, p.annotation, p.default)
            for p in by_name[name].parameters.values()
            if p.name not in ["self", *SHARED]
        ]
        actual = [
            (p.name, p.kind, p.annotation, p.default)
            for p in inspect.signature(preset).parameters.values()
        ]
        assert declared == actual, name


@pytest.mark.parametrize("name", list(presets.PRESETS))
def test_tracker_by_name(name: str) -> None:
    size = (640, 480)
    assert Tracker(name, image_size=size).config == presets.PRESETS[name]()
    changed = Tracker(name, image_size=size, max_unseen_s=3).config
    assert changed == presets.PRESETS[name](max_unseen_s=3)


def test_tracky_reid_default_is_unchanged() -> None:
    assert presets.tracky() == presets.tracky(reid=False)
    assert presets.tracky() == presets.tracky(reid=False, reid_min_similarity=0.75)
    assert presets.tracky(appearance=True) == presets.tracky(appearance=True, reid=False)


def test_tracky_reid_adds_an_appearance_stage() -> None:
    config = presets.tracky(reid=True)
    plain = presets.tracky()
    assert config.stages[:-1] == plain.stages
    assert config.stages[-1] == Match(
        dets="strong",
        tracks=("lost",),
        similarity=Appearance(),
        min_similarity=0.75,
    )
    assert config.appearance == AppearanceMemory(keep=0.9)
    # The memory weight and the minimum can be set with reid alone.
    changed = presets.tracky(reid=True, appearance_keep=0.5, reid_min_similarity=0.8)
    assert changed.appearance == AppearanceMemory(keep=0.5)
    assert changed.stages[-1].min_similarity == 0.8
    # With both, the floor stays in the first stage and the reid stage comes last.
    both = presets.tracky(reid=True, appearance=True)
    assert both.stages[:-1] == presets.tracky(appearance=True).stages
    assert both.stages[-1].similarity == Appearance()


def test_tracky_reid_options_are_checked() -> None:
    with pytest.raises(ConfigError, match="reid must be a bool, got 1"):
        presets.tracky(reid=1)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="reid_min_similarity must be at least 0 and below 1"):
        presets.tracky(reid_min_similarity=1.0)
    with pytest.raises(ConfigError, match="reid_min_similarity must be at least 0"):
        presets.tracky(reid=True, reid_min_similarity=-0.1)
    with pytest.raises(ConfigError, match=r"reid_min_similarity \(0\.8\) needs reid=True"):
        presets.tracky(reid_min_similarity=0.8)
    with pytest.raises(ConfigError, match="reid=True needs max_unseen_s above 0"):
        presets.tracky(reid=True, max_unseen_s=0)
    with pytest.raises(ConfigError, match="reid=True needs max_unseen_s above 0"):
        Tracker("tracky", reid=True, max_unseen_s=0)
    # The edges are allowed, and the maximum is strict.
    assert presets.tracky(reid=True, reid_min_similarity=0).stages[-1].min_similarity == 0.0
    assert presets.tracky(reid=True, max_unseen_s=0.1).lifecycle.max_unseen_s == 0.1


def test_tracky_appearance_options_with_reid() -> None:
    # appearance_keep is allowed with reid, but the floor options still need appearance=True.
    assert presets.tracky(reid=True, appearance_keep=0.5).appearance.keep == 0.5
    for name, value in [("appearance_distance", 0.1), ("appearance_min_iou", 0.3)]:
        with pytest.raises(
            ConfigError, match=rf"{name} \({value}\) needs tracky\(appearance=True\)"
        ):
            presets.tracky(reid=True, **{name: value})


def test_unknown_option_message() -> None:
    with pytest.raises(ConfigError) as error:
        Tracker("bytetrack", max_age=3)  # type: ignore[call-overload]
    assert str(error.value) == (
        "unknown option 'max_age' for preset 'bytetrack'. Allowed: strong_score, weak_score, "
        "new_track_score, min_iou, weak_min_iou, confirm_hits, max_unseen_s, "
        "new_track_max_iou, same_class, geometry"
    )


def test_unknown_preset() -> None:
    allowed = (
        "boosttrack, botsort, bytetrack, cbiou, deepocsort, hybridsort, ocsort, sfsort, sort, "
        "tracktrack, tracky"
    )
    with pytest.raises(ConfigError, match=rf"unknown preset 'deepsort'\. Allowed: {allowed}"):
        Tracker("deepsort")


def test_options_need_a_preset_name() -> None:
    with pytest.raises(ConfigError, match="needs a preset name"):
        Tracker(tracky.presets.sort(), max_unseen_s=1)  # type: ignore[call-overload]


@pytest.mark.parametrize(
    ("name", "options", "message"),
    [
        ("sort", {"min_score": 2}, "min_score must be between 0 and 1, got 2.0"),
        ("sort", {"min_iou": 1.0}, "min_iou must be at least 0 and below 1, got 1.0"),
        ("sort", {"confirm_hits": 0}, "confirm_hits must be between 1 and 1000000, got 0"),
        ("sort", {"max_unseen_s": -1}, "max_unseen_s must be at least 0, got -1.0"),
        ("sort", {"same_class": 1}, "same_class must be a bool, got 1"),
        ("bytetrack", {"strong_score": 2}, "strong_score must be between 0 and 1, got 2.0"),
        ("bytetrack", {"weak_score": "x"}, "weak_score must be a number, got 'x'"),
        ("bytetrack", {"new_track_score": 2}, "new_track_score must be between 0 and 1, got 2.0"),
        ("bytetrack", {"min_iou": 1.0}, "min_iou must be at least 0 and below 1, got 1.0"),
        ("bytetrack", {"confirm_hits": 1.5}, "confirm_hits must be a whole number, got 1.5"),
        ("bytetrack", {"max_unseen_s": -1}, "max_unseen_s must be at least 0, got -1.0"),
        ("bytetrack", {"same_class": None}, "same_class must be a bool, got None"),
        (
            "bytetrack",
            {"strong_score": 0.05},
            "strong_score (0.05) must not be below weak_score (0.1, the default)",
        ),
        (
            "bytetrack",
            {"weak_score": 0.7},
            "strong_score (0.6, the default) must not be below weak_score (0.7)",
        ),
        (
            "bytetrack",
            {"new_track_score": 0.5},
            "new_track_score (0.5) must not be below strong_score (0.6, the default)",
        ),
        (
            "bytetrack",
            {"strong_score": 0.8, "new_track_score": 0.7},
            "new_track_score (0.7) must not be below strong_score (0.8)",
        ),
        ("ocsort", {"min_score": 2}, "min_score must be between 0 and 1, got 2.0"),
        ("ocsort", {"direction_weight": 11}, "direction_weight must be between 0 and 10, got 11.0"),
        ("ocsort", {"direction_steps": 0}, "direction_steps must be between 1 and 30, got 0"),
        (
            "ocsort",
            {"direction_min_shift": 101},
            "direction_min_shift must be between 0 and 100, got 101.0",
        ),
        (
            "ocsort",
            {"direction_min_shift": -0.1},
            "direction_min_shift must be between 0 and 100, got -0.1",
        ),
        (
            "cbiou",
            {"buffers": 0.3},
            "buffers must be a list or tuple, got 0.3",
        ),
        (
            "cbiou",
            {"buffers": (0.3,)},
            "buffers must hold two numbers, small then large, got (0.3,)",
        ),
        ("cbiou", {"buffers": (0.3, -1)}, "buffers[1] must be between 0 and 100, got -1.0"),
        (
            "cbiou",
            {"buffers": (0.5, 0.3)},
            "buffers must hold the small number first, got (0.5, 0.3)",
        ),
        ("cbiou", {"motion_steps": 31}, "motion_steps must be between 1 and 30, got 31"),
        ("sfsort", {"new_track_score": 2}, "new_track_score must be between 0 and 1, got 2.0"),
        ("sfsort", {"min_similarity": 0.2}, "min_similarity must be at least 1/3, got 0.2"),
        ("sfsort", {"adapt_to_crowd": 1}, "adapt_to_crowd must be a bool, got 1"),
        ("sfsort", {"edge_margin": 0.5}, "edge_margin must be at least 0 and below 0.5, got 0.5"),
        ("sfsort", {"edge_unseen_s": -1}, "edge_unseen_s must be at least 0, got -1.0"),
        (
            "sfsort",
            {"weak_score": 0.9},
            "strong_score (0.82, the default) must not be below weak_score (0.9)",
        ),
        (
            "hybridsort",
            {"confidence_weight": 1.1},
            "confidence_weight must be between 0 and 1, got 1.1",
        ),
        (
            "hybridsort",
            {"direction_weight": 11},
            "direction_weight must be between 0 and 10, got 11.0",
        ),
        ("hybridsort", {"direction_steps": 0}, "direction_steps must be between 1 and 30, got 0"),
        ("hybridsort", {"appearance": 1}, "appearance must be a bool, got 1"),
        ("boosttrack", {"shape_weight": 11}, "shape_weight must be between 0 and 10, got 11.0"),
        (
            "boosttrack",
            {"mahalanobis_weight": -1},
            "mahalanobis_weight must be between 0 and 10, got -1.0",
        ),
        ("boosttrack", {"buffer": 101}, "buffer must be between 0 and 100, got 101.0"),
        ("boosttrack", {"confirm_hits": 0}, "confirm_hits must be between 1 and 1000000, got 0"),
        (
            "boosttrack",
            {"weak_score": 0.9},
            "strong_score (0.6, the default) must not be below weak_score (0.9)",
        ),
        ("boosttrack", {"appearance": 1}, "appearance must be a bool, got 1"),
        (
            "tracktrack",
            {"new_track_max_iou": 0},
            "new_track_max_iou must be above 0 and at most 1, got 0.0",
        ),
        (
            "tracktrack",
            {"new_track_max_iou": 1.1},
            "new_track_max_iou must be above 0 and at most 1, got 1.1",
        ),
        (
            "tracktrack",
            {"weak_score": 0.7},
            "strong_score (0.6, the default) must not be below weak_score (0.7)",
        ),
        ("tracktrack", {"appearance": 1}, "appearance must be a bool, got 1"),
        (
            "bytetrack",
            {"weak_min_iou": 1.0},
            "weak_min_iou must be at least 0 and below 1, got 1.0",
        ),
        (
            "bytetrack",
            {"new_track_max_iou": 0},
            "new_track_max_iou must be above 0 and at most 1, got 0.0",
        ),
        (
            "botsort",
            {"weak_min_iou": 1.0},
            "weak_min_iou must be at least 0 and below 1, got 1.0",
        ),
        (
            "botsort",
            {"new_track_max_iou": 1.1},
            "new_track_max_iou must be above 0 and at most 1, got 1.1",
        ),
        ("ocsort", {"rescue_buffer": -1}, "rescue_buffer must be between 0 and 100, got -1.0"),
        (
            "ocsort",
            {"rescue_min_iou": 1.0},
            "rescue_min_iou must be at least 0 and below 1, got 1.0",
        ),
        (
            "ocsort",
            {"new_track_max_iou": 0},
            "new_track_max_iou must be above 0 and at most 1, got 0.0",
        ),
        (
            "deepocsort",
            {"rescue_buffer": 101},
            "rescue_buffer must be between 0 and 100, got 101.0",
        ),
        (
            "deepocsort",
            {"rescue_min_iou": 1.0},
            "rescue_min_iou must be at least 0 and below 1, got 1.0",
        ),
        (
            "hybridsort",
            {"weak_min_iou": 1.0},
            "weak_min_iou must be at least 0 and below 1, got 1.0",
        ),
        ("hybridsort", {"rescue_buffer": -1}, "rescue_buffer must be between 0 and 100, got -1.0"),
        (
            "hybridsort",
            {"new_track_max_iou": 0},
            "new_track_max_iou must be above 0 and at most 1, got 0.0",
        ),
        (
            "tracky",
            {"weak_min_iou": 1.0},
            "weak_min_iou must be at least 0 and below 1, got 1.0",
        ),
        (
            "tracky",
            {"tentative_min_iou": 1.0},
            "tentative_min_iou must be at least 0 and below 1, got 1.0",
        ),
        ("tracky", {"rescue_buffer": -1}, "rescue_buffer must be between 0 and 100, got -1.0"),
        (
            "tracky",
            {"rescue_buffer": 101},
            "rescue_buffer must be between 0 and 100, got 101.0",
        ),
        (
            "tracky",
            {"new_track_max_iou": 0},
            "new_track_max_iou must be above 0 and at most 1, got 0.0",
        ),
        (
            "tracky",
            {"fade_to": 0.2},
            "fade_to (0.2) needs fade_s above 0; with fade_s 0 fading is off and fade_to "
            "has no effect, so leave it at its default",
        ),
    ],
)
def test_option_errors_name_the_option(name: str, options: dict[str, object], message: str) -> None:
    for build in (presets.PRESETS[name], partial(Tracker, name)):
        with pytest.raises(ConfigError) as error:
            build(**options)
        assert str(error.value) == message
