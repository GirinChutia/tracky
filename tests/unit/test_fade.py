"""Fading of lost tracks, as ``docs/decisions/0006-tracky-preset.md`` says.

The numbers are worked out by hand in each test. The scenes use stationary boxes, so a
lost track's box is the one it was last seen at.
"""

import math
import re
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

import tracky
from reference.tracker import CONFIRMED, LOST, Observation, ReferenceEngine, Track
from tracky import ConfigError, Lifecycle, Match, ScoreLevels, Stationary, Tracker, presets
from tracky.config import IoU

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


def reference(fade_s: float, fade_to: float) -> ReferenceEngine:
    return ReferenceEngine(
        strong=0.6,
        weak=0.1,
        new_track=0.6,
        strong_per_tenfold=0.0,
        new_track_per_tenfold=0.0,
        motion=(STATIONARY, []),
        replay_gaps=False,
        stages=[(1, 7, [(0, 0.0)], 0.2, 0.0, [])],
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


def test_preset_fades_by_default_and_botsort_does_not() -> None:
    assert presets.tracky().lifecycle == Lifecycle(fade_s=1.0, fade_to=0.5)
    assert presets.botsort().lifecycle == Lifecycle()
    assert Tracker("tracky").config == presets.tracky()


def test_tracky_is_botsort_with_fading() -> None:
    assert presets.tracky(fade_s=0) == presets.botsort()
    assert presets.tracky(fade_s=0, appearance=True) == presets.botsort(appearance=True)
    assert presets.tracky(appearance=True).stages == presets.botsort(appearance=True).stages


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
    # A floor with no fade time means nothing, so it is hidden too.
    floor_only = replace(presets.botsort(), lifecycle=Lifecycle(fade_to=0.2))
    assert "fade" not in Tracker(floor_only).explain()
    text = Tracker("tracky").explain()
    assert "fade_s" in text
    assert "fade_to" in text
    assert "(you" not in text
    assert "(you; tracky uses 1.0)" in Tracker("tracky", fade_s=2.0).explain()
