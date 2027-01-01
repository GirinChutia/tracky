"""P2 engine additions: score-scaled noise, frozen lost sizes and border re-entry."""

import dataclasses

import numpy as np
import pytest

import tracky
from reference.tracker import ReferenceEngine
from tracky import (
    ClassOverride,
    Config,
    ConstantVelocity,
    IoU,
    Lifecycle,
    Match,
    ScoreLevels,
    StreamPool,
    Tracker,
    presets,
)
from tracky._explain import explain
from tracky.tracker import _engine_arguments

IMAGE_SIZE = (2000.0, 2000.0)
# The camera turns right, so the scene moves 10 pixels to the left in each frame.
PAN = np.array([[1.0, 0.0, -10.0], [0.0, 1.0, 0.0]])


def dets(rows: list[list[float]]) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 6)


def oriented_dets(rows: list[list[float]]) -> np.ndarray:
    return np.array(rows, dtype=np.float32).reshape(-1, 7)


def reference_for(
    config: Config,
    *,
    include: tuple[str, ...] = ("lost",),
    image_size: tuple[float, float] | None = IMAGE_SIZE,
) -> ReferenceEngine:
    args = _engine_arguments(config, include, "raise", "raise", image_size=image_size, meta=b"")
    args.pop("meta")
    args["geometry"] = "oriented" if config.geometry == "oriented" else "axis_aligned"
    return ReferenceEngine(**args)


def reentry_config() -> Config:
    return Config(
        scores=ScoreLevels(strong=0.5, weak=0.5, new_track=0.5),
        stages=[
            Match(
                dets="strong",
                tracks=("confirmed", "lost"),
                similarity=IoU(),
                min_similarity=0.2,
            ),
            Match(
                dets="strong",
                tracks=("reentry",),
                similarity=IoU(buffer=0.3, track_box="last_seen"),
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
            confirm_hits=1,
            max_unseen_s=1.0,
            new_track_max_iou=1.0,
            reentry_unseen_s=8.0,
        ),
    )


def reentry_rows(frame: int, *, oriented: bool = False, camera: bool = True) -> np.ndarray:
    """Three panning anchors and a border track lost at frame 20, back at frame 100."""
    rows: list[list[float]] = []
    for k in range(3):
        cx = 1400.0 + 150.0 * k - 10.0 * frame
        cy = 350.0 + 100.0 * k
        if oriented:
            rows.append([cx, cy, 40.0, 100.0, 0.3, 0.9, 0.0])
        else:
            rows.append([cx - 20.0, cy - 50.0, cx + 20.0, cy + 50.0, 0.9, 0.0])
    if frame < 20:
        cx = 15.0 - 10.0 * frame
        cy = 150.0
    elif 100 <= frame < 105:
        cx = 15.0 - 10.0 * 19
        if camera:
            # The camera keeps moving the lost track's last-seen box.
            cx -= 10.0 * (frame - 19)
        cy = 150.0
    else:
        cx = cy = 0.0
    if cx or cy:
        if oriented:
            rows.append([cx, cy, 40.0, 100.0, 0.3, 0.9, 0.0])
        else:
            rows.append([cx - 20.0, cy - 50.0, cx + 20.0, cy + 50.0, 0.9, 0.0])
    return oriented_dets(rows) if oriented else dets(rows)


def test_reentry_keeps_a_border_track_past_max_unseen_and_matches_it() -> None:
    tracker = Tracker(reentry_config(), include=("lost",), image_size=IMAGE_SIZE)
    for frame in range(61):
        out = tracker.update(reentry_rows(frame), frame * 0.1, camera=PAN)
        row = out.ids.tolist().index(4)
        if frame >= 20:
            assert out.states[row] == 2
            assert out.det_index[row] == -1
    for frame in range(61, 101):
        out = tracker.update(reentry_rows(frame), frame * 0.1, camera=PAN)
    row = out.ids.tolist().index(4)
    assert out.det_index[row] == 3
    assert out.states[row] == 1
    assert 5 not in out.ids.tolist()


def test_reentry_stays_off_without_image_size_and_explains_it() -> None:
    tracker = Tracker("tracky")
    assert "border re-entry: off (pass image_size to enable)" in tracker.explain()
    # The same border loss is forgotten after max_unseen_s without an image size.
    plain = Tracker(reentry_config(), include=("lost",))
    for frame in range(61):
        out = plain.update(reentry_rows(frame), frame * 0.1, camera=PAN)
        if frame >= 40:
            assert 4 not in out.ids.tolist()
    # With an image size the note is gone.
    sized = Tracker("tracky", image_size=IMAGE_SIZE)
    assert "border re-entry: off" not in sized.explain()
    assert "border re-entry: acts only with camera= in update" in sized.explain()


def test_reentry_reconfigure_and_state_round_trip() -> None:
    tracker = Tracker(reentry_config(), include=("lost",), image_size=IMAGE_SIZE)
    for frame in range(30):
        tracker.update(reentry_rows(frame), frame * 0.1, camera=PAN)
    saved = tracker.to_state()
    restored = Tracker.from_state(saved)
    assert restored.to_state() == saved
    for frame in range(30, 105):
        left = tracker.update(reentry_rows(frame), frame * 0.1, camera=PAN)
        right = restored.update(reentry_rows(frame), frame * 0.1, camera=PAN)
        assert left.ids.tolist() == right.ids.tolist(), frame
        assert left.boxes.tobytes() == right.boxes.tobytes(), frame
        assert left.states.tolist() == right.states.tolist(), frame
        assert tracker.to_state() == restored.to_state(), frame
        if frame == 100:
            row = left.ids.tolist().index(4)
            assert left.det_index[row] == 3
    # Reconfigure toggles the new motion fields and border re-entry live.
    changed = dataclasses.replace(
        tracker.config,
        motion=dataclasses.replace(
            tracker.config.motion, noise_by_score=False, freeze_lost_size=False
        ),
    )
    tracker.reconfigure(changed)
    assert tracker.config.motion.noise_by_score is False
    tracker.reconfigure(presets.tracky(reentry_unseen_s=0.0), image_size=None)
    assert tracker.config.lifecycle.reentry_unseen_s == 0.0
    tracker.reconfigure("tracky", image_size=IMAGE_SIZE)
    assert tracker.config.lifecycle.reentry_unseen_s == 8.0
    tracker.update(reentry_rows(105), 10.5, camera=PAN)


@pytest.mark.parametrize("geometry", ["axis_aligned", "oriented"])
@pytest.mark.parametrize("camera", [False, True])
def test_rust_and_reference_agree_with_all_three_features(geometry: str, camera: bool) -> None:
    config = presets.tracky(geometry=geometry)  # type: ignore[arg-type]
    oriented = geometry == "oriented"
    include = ("tentative", "lost")
    tracker = Tracker(config, include=include, image_size=IMAGE_SIZE)
    reference = reference_for(config, include=include)
    matrix = PAN if camera else None
    for frame in range(120):
        time = frame * 0.1
        rows = reentry_rows(frame, oriented=oriented, camera=camera)
        got = tracker.update(rows, time, camera=matrix)
        want = reference.update(rows, time, matrix)
        assert got.ids.tolist() == want[0].tolist(), frame
        assert got.det_index.tolist() == want[4].tolist(), frame
        assert got.states.tolist() == want[5].tolist(), frame
        if got.ids.size:
            np.testing.assert_allclose(got.boxes, want[1], atol=0.5, rtol=1e-4)
        if frame == 100:
            # Without the matrix nothing says the camera pans, so the track is long gone.
            found = got.ids[got.det_index == 3].tolist()
            assert (found == [4]) is camera, (geometry, camera)


def test_reference_forwards_all_three_features() -> None:
    config = reentry_config()
    tracker = Tracker(config, include=("lost",), image_size=IMAGE_SIZE)
    reference = reference_for(config)
    for frame in range(45):
        rows = reentry_rows(frame)
        got = tracker.update(rows, frame * 0.1, camera=PAN)
        want = reference.update(rows, frame * 0.1, PAN)
        assert got.ids.tolist() == want[0].tolist(), frame
        assert got.states.tolist() == want[5].tolist(), frame
    assert reference.pan > 0.35
    assert any(track.away for track in reference.tracks)


def test_stream_pool_and_per_class_work_with_s2() -> None:
    config = dataclasses.replace(presets.tracky(), per_class={0: ClassOverride(max_unseen_s=2.0)})
    with StreamPool(config, workers=2, fps=10, image_size=(640, 480)) as pool:
        pool.add("a")
        pool.add("b")
        for frame in range(5):
            rows = dets([[100.0 + frame, 100.0, 140.0 + frame, 180.0, 0.9, 0.0]])
            out_a = pool.update("a", rows)
            out_b = pool.update("b", rows)
        assert out_a.ids.tolist() == [1]
        assert out_b.ids.tolist() == [1]


def test_s2_config_serialization_round_trips() -> None:
    config = presets.tracky()
    data = config.to_dict()
    assert data["motion"]["noise_by_score"] is True
    assert data["motion"]["noise_score_scale"] == 2.5
    assert data["motion"]["noise_score_floor"] == 0.25
    assert data["motion"]["freeze_lost_size"] is True
    assert data["lifecycle"]["reentry_unseen_s"] == 8.0
    assert data["lifecycle"]["reentry_margin"] == 0.0
    assert data["lifecycle"]["reentry_min_pan"] == 0.35
    assert data["lifecycle"]["reentry_pan_tau_s"] == 3.0
    assert Config.from_dict(data) == config


def test_tracky_reentry_option_is_live_in_explain() -> None:
    tracker = Tracker("tracky", reentry_unseen_s=0.0)
    assert tracker.explain().count("(you; tracky uses 8.0)") == 1
    assert all(stage.tracks != ("reentry",) for stage in tracker.config.stages)
    with_image = Tracker("tracky", image_size=(640, 480)).explain()
    assert "reentry_unseen_s" in with_image
    assert "border re-entry: off" not in with_image


def test_constant_velocity_noise_options_are_validated() -> None:
    for changes, message in [
        ({"noise_score_scale": 0.0}, "noise_score_scale must be above 0"),
        ({"noise_score_scale": float("inf")}, "noise_score_scale must be finite"),
        ({"noise_score_floor": 0.0}, "noise_score_floor must be above 0"),
        ({"noise_score_floor": float("nan")}, "noise_score_floor must be finite"),
        ({"noise_by_score": 1}, "noise_by_score must be a bool"),
        ({"freeze_lost_size": 1}, "freeze_lost_size must be a bool"),
    ]:
        with pytest.raises(tracky.ConfigError, match=message):
            ConstantVelocity(**changes)  # type: ignore[arg-type]


def test_lifecycle_reentry_options_are_validated() -> None:
    for changes, message in [
        ({"reentry_unseen_s": -1.0}, "reentry_unseen_s must be at least 0"),
        ({"reentry_unseen_s": float("inf")}, "reentry_unseen_s must be finite"),
        ({"reentry_margin": -0.1}, "reentry_margin must be at least 0"),
        ({"reentry_margin": 0.5}, "reentry_margin must be at least 0 and below 0.5"),
        ({"reentry_min_pan": -0.1}, "reentry_min_pan must be at least 0"),
        ({"reentry_pan_tau_s": 0.0}, "reentry_pan_tau_s must be above 0"),
        ({"reentry_pan_tau_s": float("inf")}, "reentry_pan_tau_s must be finite"),
    ]:
        with pytest.raises(tracky.ConfigError, match=message):
            Lifecycle(**changes)  # type: ignore[arg-type]
    config = Config(
        scores=ScoreLevels(strong=0.6, weak=0.6, new_track=0.6),
        stages=[Match(tracks=("reentry",))],
        lifecycle=Lifecycle(reentry_unseen_s=8.0),
    )
    assert config.stages[0].tracks == ("reentry",)


def test_reentry_margin_counts_as_the_border() -> None:
    def run(margin: float) -> bool:
        config = dataclasses.replace(
            reentry_config(),
            lifecycle=dataclasses.replace(
                reentry_config().lifecycle,
                reentry_unseen_s=8.0,
                reentry_margin=margin,
            ),
        )
        tracker = Tracker(config, include=("lost",), image_size=(1000.0, 1000.0))
        for frame in range(61):
            rows: list[list[float]] = []
            for k in range(3):
                cx, y = 500.0 + 100.0 * k, 100.0 * k + 10.0 * frame
                rows.append([cx - 20.0, y, cx + 20.0, y + 100.0, 0.9, 0.0])
            # A box at x1=95 is inside the image (not away at margin 0) but inside
            # the 10% border of a 1000 px image (x1 < 100), so it is away only then.
            if frame < 20:
                rows.append([95.0, 100.0, 135.0, 200.0, 0.9, 0.0])
            # The camera tilts, so the lost box keeps its distance to the left side.
            tilt = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 10.0]])
            out = tracker.update(dets(rows), frame * 0.1, camera=tilt)
            if frame == 60:
                return 4 in out.ids.tolist()
        return False

    assert run(0.0) is False
    assert run(0.1) is True


def test_reentry_works_with_per_class_override() -> None:
    config = dataclasses.replace(
        presets.tracky(),
        per_class={0: ClassOverride(max_unseen_s=2.0)},
    )
    tracker = Tracker(config, include=("lost",), image_size=IMAGE_SIZE)
    for frame in range(101):
        out = tracker.update(reentry_rows(frame), frame * 0.1, camera=PAN)
    row = out.ids.tolist().index(4)
    assert out.det_index[row] == 3
    assert tracker.config.per_class[0][1] == ClassOverride(max_unseen_s=2.0)


def test_reentry_margin_works_for_oriented_reference_parity() -> None:
    config = dataclasses.replace(
        presets.tracky(geometry="oriented"),
        lifecycle=dataclasses.replace(presets.tracky().lifecycle, reentry_margin=0.02),
    )
    tracker = Tracker(config, include=("lost",), image_size=IMAGE_SIZE)
    reference = reference_for(config)
    for frame in range(30):
        time = frame * 0.1
        rows = reentry_rows(frame, oriented=True)
        got = tracker.update(rows, time, camera=PAN)
        want = reference.update(rows, time, PAN)
        assert got.ids.tolist() == want[0].tolist(), frame
        assert got.det_index.tolist() == want[4].tolist(), frame


def test_explain_shows_the_new_s2_settings_when_on() -> None:
    text = Tracker("tracky").explain()
    for name in (
        "noise_by_score",
        "noise_score_scale",
        "noise_score_floor",
        "freeze_lost_size",
        "reentry_unseen_s",
        "reentry_margin",
        "reentry_min_pan",
        "reentry_pan_tau_s",
    ):
        assert name in text
    custom = dataclasses.replace(
        presets.tracky(),
        motion=ConstantVelocity(position_noise=0.25),
    )
    custom_text = explain(custom, "tracky", {})
    assert "(you; tracky uses True)" in custom_text


def test_unknown_track_state_is_still_refused() -> None:
    with pytest.raises(tracky.ConfigError, match=r"Match\.tracks must hold one or more"):
        Match(tracks=("mystery",))  # type: ignore[arg-type]
