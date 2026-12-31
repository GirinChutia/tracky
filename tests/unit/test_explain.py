"""`Tracker.explain`."""

import pytest

import tracky
from tracky import ClassOverride, Config, Match, ScoreLevels, Tracker
from tracky._explain import explain


def test_design_example() -> None:
    text = Tracker("bytetrack", fps=30, max_unseen_s=2.0).explain()
    assert (
        "lifecycle\n"
        "  confirm_hits          2\n"
        "  max_unseen_s          2.0    (you; bytetrack uses 1.0)\n"
        "  new_track_max_iou     0.5\n"
        "  max_tracks            1000\n"
    ) in text
    assert text.count("(you") == 1


def test_every_value_is_shown() -> None:
    config = tracky.presets.bytetrack()
    text = Tracker(config).explain()
    off = {
        "strong_per_tenfold",
        "new_track_per_tenfold",
        "replay_gaps",
        "noise_by_score",
        "noise_score_scale",
        "noise_score_floor",
        "freeze_lost_size",
        "edge_margin",
        "edge_unseen_s",
        "fade_s",
        "fade_to",
        "reentry_unseen_s",
        "reentry_margin",
        "reentry_min_pan",
        "reentry_pan_tau_s",
        "min_similarity_per_tenfold",
        "prefer",
    }
    for part in (config.scores, config.motion, config.lifecycle, config.stages[0]):
        for name in part.__dataclass_fields__:
            assert (f"  {name} " in text) == (name not in off), name
    for expected in (
        "type                  ConstantVelocity",
        "custom config",
        "same_class            True",
        "stages[0]",
        "stages[1]",
        "tracks                tentative, confirmed, lost, reentry",
        "similarity            IoU(buffer=0.0)",
        "time                  timestamp on every call",
        "invalid               raise",
        "on_bad_time           raise",
        "include               none",
    ):
        assert expected in text
    assert "(you" not in text


def test_tracker_options_are_shown() -> None:
    text = Tracker(
        "sort", fps=25, invalid="drop", on_bad_time="skip", include=("lost", "tentative")
    ).explain()
    assert text.startswith("preset sort\n")
    for expected in ("fps = 25.0", "drop", "skip", "tentative, lost"):
        assert expected in text
    assert "(you" not in text


def test_derived_and_string_values_are_marked() -> None:
    text = Tracker("bytetrack", strong_score=0.7, same_class=False).explain()
    assert "strong                0.7    (you; bytetrack uses 0.6)" in text
    assert "new_track             0.7    (you; bytetrack uses 0.6)" in text
    assert "same_class            False  (you; bytetrack uses True)" in text


def test_missing_stage_is_marked() -> None:
    text = Tracker("bytetrack", weak_score=0.6).explain()
    assert "stages[1]: none (you; bytetrack has one)" in text


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        (
            "ocsort",
            ["replay_gaps           True", "prefer                Direction(per_radian=0.2"],
        ),
        (
            "hybridsort",
            [
                "replay_gaps           True",
                "similarity            IoU(buffer=0.0) * HeightOverlap()",
                "prefer                Direction(per_radian=0.2, steps=3, "
                "min_shift=1.0), Confidence(weight=0.2)",
            ],
        ),
        (
            "boosttrack",
            [
                "type                  ConstantVelocity",
                "similarity            IoU(buffer=0.15)",
                "min_similarity        0.25",
                "confirm_hits          3",
                "prefer                Shape(weight=0.25), Mahalanobis(weight=0.25)",
            ],
        ),
        (
            "tracktrack",
            [
                "type                  ConstantVelocity",
                "similarity            IoU(buffer=0.0) * HeightOverlap()",
                "confirm_hits          2",
                "new_track_max_iou     0.5",
                "tracks                confirmed",
            ],
        ),
        (
            "cbiou",
            ["type                  AverageVelocity", "similarity            IoU(buffer=0.5)"],
        ),
        (
            "sfsort",
            [
                "type                  Stationary",
                "strong_per_tenfold    -0.1",
                "new_track_per_tenfold 0.1",
                "min_similarity_per_tenfold 0.05",
                "edge_margin           0.1",
                "edge_unseen_s         0.7",
                "image_size            640.0, 480.0",
            ],
        ),
    ],
)
def test_presets_show_what_they_turn_on(preset: str, expected: list[str]) -> None:
    text = Tracker(preset, image_size=(640, 480)).explain()
    for part in expected:
        assert part in text
    assert "(you" not in text


def test_turning_a_setting_off_is_marked() -> None:
    text = Tracker("sfsort", adapt_to_crowd=False, new_track_score=0.9, edge_margin=0).explain()
    assert "strong_per_tenfold    0.0    (you; sfsort uses -0.1)" in text
    assert "edge_margin           0.0    (you; sfsort uses 0.1)" in text
    text = Tracker("ocsort", direction_weight=0).explain()
    assert (
        "prefer                none   (you; ocsort uses Direction(per_radian=0.2, steps=3, "
        "min_shift=1.0))" in text
    )
    text = Tracker("ocsort", direction_min_shift=0).explain()
    assert "min_shift=0.0)" in text
    text = Tracker("hybridsort", appearance=True).explain()
    assert "appearance" in text
    assert "AppearanceBonus(weight=0.75, boost=0.5)" in text
    text = Tracker("tracktrack", new_track_max_iou=1.0).explain()
    assert "new_track_max_iou     1.0    (you; tracktrack uses 0.5)" in text
    text = Tracker("tracktrack", appearance=True).explain()
    assert "AppearanceFloor(max_distance=0.25, min_iou=0.5)" in text
    text = Tracker("boosttrack", shape_weight=0, mahalanobis_weight=0).explain()
    assert (
        "prefer                none   (you; boosttrack uses Shape(weight=0.25), "
        "Mahalanobis(weight=0.25))" in text
    )
    text = Tracker("boosttrack", appearance=True).explain()
    assert "appearance" in text
    assert (
        "Shape(weight=0.25), Mahalanobis(weight=0.25), "
        "AppearanceBonus(weight=0.75, boost=0.5)" in text
    )


def test_another_motion_model_is_marked_once() -> None:
    config = tracky.presets.bytetrack()
    text = explain(config, "ocsort", {})
    assert "type                  ConstantVelocity\n" in text
    text = explain(config, "cbiou", {})
    assert "type                  ConstantVelocity (you; cbiou uses AverageVelocity)" in text
    text = explain(tracky.presets.sfsort(), "cbiou", {})
    assert "type                  Stationary (you; cbiou uses AverageVelocity)" in text


def test_reid_shows_the_appearance_section_and_its_stage() -> None:
    text = Tracker("tracky", fps=30, reid=True).explain()
    assert "appearance" in text
    assert "by_score" in text
    assert "keep                  0.9" in text
    assert "(you; tracky has no appearance)" in text
    assert "stages[5]" in text
    assert "Appearance()" in text
    assert "(you; tracky has no stages[5])" in text


def test_long_values_keep_a_space_before_the_mark() -> None:
    text = Tracker("bytetrack", max_unseen_s=1234567.0).explain()
    assert "1234567.0 (you; bytetrack uses 1.0)" in text


def test_class_groups_are_shown_only_when_nonempty() -> None:
    config = Config(
        stages=[Match(dets="any")],
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.6),
    )
    text = explain(config, None, {})
    assert "class_groups" not in text
    grouped = Config(
        stages=[Match(dets="any")],
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.6),
        class_groups=[[5, 2, 7]],
    )
    text = explain(grouped, None, {})
    assert "same_class            True" in text
    assert "class_groups          (2, 5, 7)" in text


def test_per_class_sections_show_only_set_fields_and_global_value() -> None:
    config = Config(
        stages=[Match(dets="any")],
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.7),
        lifecycle=tracky.Lifecycle(max_unseen_s=1.0),
        per_class={
            2: ClassOverride(max_unseen_s=3.0, strong_score=0.8, new_track_score=0.8),
        },
    )
    text = explain(config, None, {})
    assert "per_class[2]" in text
    assert "strong_score          0.8    (class override; global 0.6)" in text
    assert "new_track_score       0.8    (class override; global 0.7)" in text
    assert "max_unseen_s          3.0    (class override; global 1.0)" in text
    section = text.split("per_class[2]", 1)[1].split("\n\n", 1)[0]
    assert "weak_score" not in section
    assert "confirm_hits" not in section
    assert "(you" not in text


def test_per_class_explain_keeps_an_override_equal_to_the_global_value() -> None:
    config = Config(
        stages=[Match(dets="any")],
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.6),
        per_class={0: ClassOverride(fade_s=0.0, fade_to=0.25)},
    )
    text = explain(config, None, {})
    assert "per_class[0]" in text
    assert "fade_s                0.0    (class override; global 0.0)" in text
    assert "fade_to               0.25   (class override; global 0.5)" in text
