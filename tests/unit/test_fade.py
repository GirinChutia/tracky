"""Fading of lost tracks, as ``docs/decisions/0006-tracky-preset.md`` says.

The numbers are worked out by hand in each test. The scenes use stationary boxes, so a
lost track's box is the one it was last seen at.
"""

import math
import re
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import pytest

import tracky
from reference.tracker import (
    APPEARANCE_FLOOR,
    CONFIRMED,
    LOST,
    Observation,
    ReferenceEngine,
    Track,
)
from tracky import (
    AppearanceFloor,
    AppearanceMemory,
    Config,
    ConfigError,
    IoU,
    Lifecycle,
    Match,
    Score,
    ScoreLevels,
    Stationary,
    Tracker,
    presets,
)

BOX = np.array([0.0, 0.0, 100.0, 100.0])
BOX_AT_0 = (0, 0, 100, 100)
STATIONARY = 2  # the motion of the reference engine


def config(fade_s: float, fade_to: float, min_iou: float = 0.2) -> tracky.Config:
    """Stationary boxes, one strong stage on IoU; lost tracks are kept for 20 seconds."""
    return tracky.Config(
        scores=ScoreLevels(strong=0.6, weak=0.6, new_track=0.6),
        motion=Stationary(),
        stages=[Match(dets="strong", similarity=IoU(), min_similarity=min_iou)],
        lifecycle=Lifecycle(confirm_hits=1, max_unseen_s=20.0, fade_s=fade_s, fade_to=fade_to),
    )


def dets(*boxes: tuple[float, float, float, float]) -> np.ndarray:
    """Strong detections, one row per box ``x1, y1, x2, y2``."""
    rows = [[*box, 0.9, 0.0] for box in boxes]
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def reference(fade_s: float, fade_to: float, min_iou: float = 0.2) -> ReferenceEngine:
    return ReferenceEngine(
        strong=0.6,
        weak=0.1,
        new_track=0.6,
        strong_per_tenfold=0.0,
        new_track_per_tenfold=0.0,
        motion=(STATIONARY, []),
        replay_gaps=False,
        stages=[(1, 7, [(0, 0.0)], min_iou, 0.0, [])],
        confirm_hits=1,
        max_unseen_s=20.0,
        max_tracks=10,
        same_class=True,
        include=0,
        drop_invalid=False,
        skip_bad_time=False,
        edge_margin=0.0,
        edge_unseen_s=1.0,
        fade_s=fade_s,
        fade_to=fade_to,
    )


def lost_track(last_seen: float, state: int = LOST) -> Track:
    x = np.concatenate([np.array([50.0, 50.0, 100.0, 100.0]), np.zeros(4)])
    p = np.zeros((8, 8))
    return Track(
        id=1,
        x=x,
        p=p,
        state=state,
        score=0.9,
        class_id=0,
        det_index=-1,
        hits=1,
        start_time=0.0,
        last_seen=last_seen,
        observations=[Observation(BOX.copy(), last_seen)],
        filter_at_last=(x.copy(), p.copy()),
    )


def factor_at(time: float, fade_s: float, fade_to: float, state: int = LOST) -> float:
    """The factor the reference gives a track that was last seen at 0, at ``time``."""
    subject = reference(fade_s, fade_to)
    subject.tracks = [lost_track(0.0, state)]
    subject.time = time
    return float(subject.fade_factors([0])[0])


def test_factor_after_one_frame_after_a_second_and_far_beyond() -> None:
    # Floor 0: e^-0.1 after one frame at 10 per second, e^-1 after one second.
    assert factor_at(0.1, 1.0, 0.0) == pytest.approx(math.exp(-0.1), rel=1e-6)
    assert factor_at(1.0, 1.0, 0.0) == pytest.approx(math.exp(-1.0), rel=1e-6)
    # Floor 0.5: a second is already at the floor, and far beyond it stays there.
    assert factor_at(0.1, 1.0, 0.5) == pytest.approx(math.exp(-0.1), rel=1e-6)
    assert factor_at(1.0, 1.0, 0.5) == 0.5
    assert factor_at(1e9, 1.0, 0.5) == 0.5


def test_a_track_that_is_not_lost_is_not_faded() -> None:
    assert factor_at(10.0, 1.0, 0.0, state=CONFIRMED) == 1.0


def test_fading_off_gives_factor_one() -> None:
    assert factor_at(10.0, 0.0, 0.0) == 1.0


def test_a_lost_track_loses_a_detection_it_wins_without_fading() -> None:
    # Track 1 is lost from t = 0.5 on; track 2 is still matched. At t = 1 the one detection
    # overlaps track 1 with IoU 0.818 (90 over 110) and track 2 with 0.538 (70 over 130).
    # Track 1 has been unseen for 1 s: 0.818 * e^-1 = 0.301, above 0.2 and below 0.538.
    left, right = (0, 0, 100, 100), (40, 0, 140, 100)
    overlap = (10, 0, 110, 100)
    results = []
    for fade_s in (0.0, 1.0):
        tracker = Tracker(config(fade_s, 0.0))
        assert list(tracker.update(dets(left, right), 0.0).ids) == [1, 2]
        assert list(tracker.update(dets(right), 0.5).ids) == [2]
        tracks = tracker.update(dets(overlap), 1.0)
        results.append((list(tracks.ids), list(tracks.det_index)))
    assert results[0] == ([1], [0]), "without fading the lost track takes it"
    assert results[1] == ([2], [0]), "with fading the confirmed track takes it"


@pytest.mark.parametrize(("x", "revived"), [(41, True), (44, False)])
def test_a_long_lost_track_is_revived_only_above_iou_0_4(x: int, revived: bool) -> None:
    # Factor 0.5 after 20 s. IoU 0.418 (59 over 141) gives 0.209, above 0.2; IoU 0.389
    # (56 over 144) gives 0.194, below, and starts a new track.
    tracker = Tracker(config(1.0, 0.5))
    assert list(tracker.update(dets(BOX_AT_0), 0.0).ids) == [1]
    tracker.update(dets(), 1.0)
    tracks = tracker.update(dets((x, 0, x + 100, 100)), 20.0)
    assert list(tracks.ids) == [1 if revived else 2]


def test_presets_have_fading_off_by_default() -> None:
    assert presets.tracky().lifecycle == Lifecycle(
        confirm_hits=2,
        max_unseen_s=1.5,
        new_track_max_iou=0.5,
        fade_s=0.0,
        fade_to=0.5,
        reentry_unseen_s=8.0,
        reentry_margin=0.0,
        reentry_min_pan=0.35,
        reentry_pan_tau_s=3.0,
    )
    assert presets.botsort().lifecycle == Lifecycle(
        confirm_hits=2, max_unseen_s=1.0, new_track_max_iou=0.5
    )
    assert Tracker("tracky").config == presets.tracky()
    # Fading is still an option.
    assert presets.tracky(fade_s=1.0).lifecycle.fade_s == 1.0


def test_tracky_differs_from_botsort_and_can_still_fade() -> None:
    assert presets.tracky(fade_s=0) != presets.botsort()
    assert presets.tracky(fade_s=0, appearance=True) != presets.botsort(appearance=True)
    assert (
        presets.tracky(fade_s=1.0, appearance=True).stages == presets.tracky(appearance=True).stages
    )


def test_tracky_options_are_checked_by_name() -> None:
    with pytest.raises(ConfigError, match="fade_s must be at least 0, got -1"):
        presets.tracky(fade_s=-1)
    with pytest.raises(ConfigError, match=re.escape("fade_to must be between 0 and 1, got 1.5")):
        presets.tracky(fade_to=1.5)
    with pytest.raises(ConfigError, match="unknown option 'max_age' for preset 'tracky'"):
        Tracker("tracky", max_age=3)  # type: ignore[call-overload]
    with pytest.raises(ConfigError, match="needs tracky\\(appearance=True\\)"):
        presets.tracky(appearance_keep=0.5)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"fade_s": -1.0}, "Lifecycle.fade_s must be at least 0, got -1"),
        ({"fade_s": math.inf}, "Lifecycle.fade_s must be finite"),
        ({"fade_s": math.nan}, "Lifecycle.fade_s"),
        ({"fade_to": -0.1}, "Lifecycle.fade_to must be between 0 and 1"),
        ({"fade_to": 1.5}, "Lifecycle.fade_to must be between 0 and 1, got 1.5"),
    ],
)
def test_bad_fading_values_are_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message.replace("(", "\\(")):
        Lifecycle(**changes)


def test_the_edges_are_allowed() -> None:
    assert Lifecycle(fade_s=0, fade_to=0).fade_to == 0.0
    assert Lifecycle(fade_s=1e-9, fade_to=1).fade_to == 1.0


def test_explain_shows_fading_only_when_it_is_on() -> None:
    assert "fade" not in Tracker("botsort").explain()
    assert "fade" not in Tracker("tracky").explain()
    # A floor with no fade time means nothing, so it is hidden too.
    floor_only = replace(presets.botsort(), lifecycle=Lifecycle(fade_to=0.2))
    assert "fade" not in Tracker(floor_only).explain()
    text = Tracker("tracky", fade_s=1.0).explain()
    assert "fade_s" in text
    assert "fade_to" in text
    assert "(you; tracky uses 0.0)" in text
    assert "(you; tracky uses 0.0)" in Tracker("tracky", fade_s=2.0).explain()


def test_a_lost_track_with_its_own_look_comes_back_after_fading() -> None:
    """Track A is lost from t = 0; B, beside it with another look, is still followed.

    At t = 0.7 only one detection, D, is seen, with A's look. D overlaps A with IoU 0.538 (70
    over 130) and B with 0.320 (48.5 over 151.5). Faded, A's similarity is 0.538 * 0.5 = 0.269,
    below B's 0.320, so B would take D. The floor reads the similarity before fading, 0.538 > 0.5,
    and A's look gives the pair 1.0. A takes D.
    """
    look_a, look_b = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
    subject = Tracker("tracky", appearance=True, fade_s=1.0, confirm_hits=1)
    subject.update(dets((0, 0, 100, 100), (81.5, 0, 181.5, 100)), 0.0, embeddings=[look_a, look_b])
    subject.update(dets((81.5, 0, 181.5, 100)), 0.35, embeddings=[look_b])
    out = subject.update(dets((30, 0, 130, 100)), 0.7, embeddings=[look_a])
    assert list(out.ids) == [1]
    assert list(out.det_index) == [0]


def appearance_reference(fade_s: float, fade_to: float, appearance: bool = True) -> ReferenceEngine:
    """The reference of the ``tracky`` preset, with or without appearance."""
    prefer = [(APPEARANCE_FLOOR, 0.25, 0.5, 0.0)] if appearance else []
    return ReferenceEngine(
        strong=0.6,
        weak=0.1,
        new_track=0.7,
        strong_per_tenfold=0.0,
        new_track_per_tenfold=0.0,
        motion=(STATIONARY, []),
        replay_gaps=False,
        stages=[
            (1, 7, [(0, 0.0)], 0.2, 0.0, prefer),
            (2, 7, [(0, 0.0)], 0.2, 0.0, []),
        ],
        confirm_hits=1,
        max_unseen_s=1.0,
        max_tracks=1000,
        same_class=True,
        include=0,
        drop_invalid=False,
        skip_bad_time=False,
        edge_margin=0.0,
        edge_unseen_s=1.0,
        appearance=(0.9, False) if appearance else None,
        fade_s=fade_s,
        fade_to=fade_to,
    )


def test_the_look_scene_agrees_with_the_reference_with_and_without_fading() -> None:
    """The appearance floor reads the similarity before fading in both implementations."""
    look_a, look_b = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
    frames = [
        (0.0, dets((0, 0, 100, 100), (81.5, 0, 181.5, 100)), [look_a, look_b]),
        (0.35, dets((81.5, 0, 181.5, 100)), [look_b]),
        (0.7, dets((30, 0, 130, 100)), [look_a]),
    ]
    for fade_s in (0.0, 1.0):
        config = Config(
            scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.7),
            stages=[
                Match(
                    dets="strong",
                    min_similarity=0.2,
                    prefer=[AppearanceFloor(max_distance=0.25, min_iou=0.5)],
                ),
                Match(dets="weak", min_similarity=0.2),
            ],
            lifecycle=Lifecycle(confirm_hits=1, max_unseen_s=1.0, fade_s=fade_s, fade_to=0.5),
            appearance=AppearanceMemory(keep=0.9),
        )
        subject = Tracker(config)
        want = appearance_reference(fade_s, 0.5)
        for time, rows, embeddings in frames:
            out = subject.update(rows, time, embeddings=embeddings)
            reference_out = want.update(
                rows, time, embeddings=np.array(embeddings, dtype=np.float32)
            )
            assert list(out.ids) == reference_out[0].tolist(), time
            assert list(out.det_index) == reference_out[4].tolist(), time
            if time == 0.7:
                assert list(out.ids) == [1]


def test_the_reid_stage_does_not_fade_lost_tracks() -> None:
    subject = Tracker("tracky", reid=True, fade_s=1.0, confirm_hits=1)
    look = [1.0, 0.0]
    assert list(subject.update(dets((0, 0, 100, 100)), 0.0, embeddings=[look]).ids) == [1]
    subject.update(dets(), 0.1, embeddings=[])
    # Unseen for 0.9 s with fade_s 1: a spatial stage would multiply the pair by e^-0.9 ~ 0.41,
    # below 0.75, but the reid stage ignores fading and the look matches at 1.0.
    out = subject.update(dets((500, 0, 600, 100)), 0.9, embeddings=[look])
    assert list(out.ids) == [1]
    assert list(out.det_index) == [0]


def test_fading_is_optional_and_does_not_change_the_stages() -> None:
    assert presets.tracky(fade_s=0).stages == presets.tracky(fade_s=1.0).stages
    assert (
        presets.tracky(fade_s=0, appearance=True).stages
        == presets.tracky(fade_s=1.0, appearance=True).stages
    )
    assert presets.tracky().lifecycle.fade_s == 0.0
    assert presets.tracky(fade_s=1.0).lifecycle.fade_s == 1.0


def test_fade_to_needs_fade_s() -> None:
    with pytest.raises(ConfigError, match=re.escape("fade_to (0.2) needs fade_s above 0")):
        presets.tracky(fade_s=0, fade_to=0.2)
    # Without fading, the default fade_to is accepted.
    assert presets.tracky().lifecycle.fade_s == 0.0
    assert presets.tracky().lifecycle.fade_to == 0.5
    assert presets.tracky(fade_s=0, fade_to=0.5) == presets.tracky()


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(presets.tracky, id="preset"),
        pytest.param(partial(Tracker, "tracky"), id="tracker"),
    ],
)
@pytest.mark.parametrize("fade_to", [0.0, 0.2, 1.0])
def test_fade_to_other_than_default_needs_fade_s(
    build: Callable[..., Config], fade_to: float
) -> None:
    with pytest.raises(ConfigError, match=r"fade_to .* needs fade_s above 0"):
        build(fade_s=0, fade_to=fade_to)


def test_fade_to_default_and_positive_fade_s_are_accepted() -> None:
    # An explicit default is indistinguishable from leaving it out, and is accepted.
    assert presets.tracky(fade_s=0, fade_to=0.5) == presets.tracky()
    assert Tracker("tracky", fade_s=0, fade_to=0.5).config == presets.tracky()
    assert presets.tracky(fade_s=1.0, fade_to=0.2).lifecycle == Lifecycle(
        confirm_hits=2,
        max_unseen_s=1.5,
        new_track_max_iou=0.5,
        fade_s=1.0,
        fade_to=0.2,
        reentry_unseen_s=8.0,
        reentry_margin=0.0,
        reentry_min_pan=0.35,
        reentry_pan_tau_s=3.0,
    )
    assert Tracker("tracky", fade_s=1.0, fade_to=1.0).config.lifecycle == Lifecycle(
        confirm_hits=2,
        max_unseen_s=1.5,
        new_track_max_iou=0.5,
        fade_s=1.0,
        fade_to=1.0,
        reentry_unseen_s=8.0,
        reentry_margin=0.0,
        reentry_min_pan=0.35,
        reentry_pan_tau_s=3.0,
    )
    # Out-of-range fade_to is still reported as a range error first.
    with pytest.raises(ConfigError, match=re.escape("fade_to must be between 0 and 1, got 1.5")):
        presets.tracky(fade_s=0, fade_to=1.5)


def test_reference_and_engine_agree_when_the_faded_similarity_underflows() -> None:
    """The factor e^-102 for 1.02 s unseen with fade_s 0.01, about 1.2e-44, is a float32 subnormal.

    Its product with IoU 0.05 is about 6e-46, below half the smallest float32 and so 0. The
    engine's similarity is 0 and the pair is not allowed, even with a minimum of 0. The reference
    rounds the faded similarity to float32 as well, so it agrees; in float64 it would not.
    """
    subject = Tracker(config(0.01, 0.0, min_iou=0.0))
    want = reference(0.01, 0.0, min_iou=0.0)
    # IoU 9.5 / 190.5 = 0.0499 with the box at 0.
    steps = [(0.0, dets(BOX_AT_0)), (0.5, dets()), (1.02, dets((90.5, 0, 190.5, 100)))]
    for time, rows in steps:
        out = subject.update(rows, time)
        ids, *_ = want.update(rows, time)
        assert list(out.ids) == list(ids)
    assert list(out.ids) == [2]


def test_reference_and_engine_agree_when_an_unfaded_similarity_underflows() -> None:
    """A tiny float32 score multiplied by IoU 1/3 rounds to 0 in the engine.

    ``np.nextafter(0, 1)`` in float32 is the smallest subnormal. With IoU 1/3 its product is
    below half of it, so the engine's similarity is 0 and the pair is not allowed. The
    reference rounds the product to float32 too, so it also refuses the pair and starts a new
    track instead of keeping the first.
    """
    tiny = float(np.nextafter(np.float32(0), np.float32(1)))
    config = Config(
        scores=ScoreLevels(strong=0.0, weak=0.0, new_track=0.0),
        motion=Stationary(),
        stages=[Match(similarity=Score() * IoU(), min_similarity=0.0)],
        lifecycle=Lifecycle(max_unseen_s=20.0),
    )
    subject = Tracker(config)
    want = ReferenceEngine(
        strong=0.0,
        weak=0.0,
        new_track=0.0,
        strong_per_tenfold=0.0,
        new_track_per_tenfold=0.0,
        motion=(STATIONARY, []),
        replay_gaps=False,
        stages=[(1, 7, [(0, 0.0), (1, 0.0)], 0.0, 0.0, [])],
        confirm_hits=1,
        max_unseen_s=20.0,
        max_tracks=10,
        same_class=True,
        include=0,
        drop_invalid=False,
        skip_bad_time=False,
        edge_margin=0.0,
        edge_unseen_s=1.0,
    )
    first = np.array([[0, 0, 100, 100, 0.9, 0]], dtype=np.float32)
    tiny_row = np.array([[50, 0, 150, 100, tiny, 0]], dtype=np.float32)
    for time, rows in [(0.0, first), (1.0, tiny_row)]:
        out = subject.update(rows, time)
        ids, *_ = want.update(rows, time)
        assert list(out.ids) == list(ids), time
    assert list(out.ids) == [2]
