"""`Tracker.explain`."""

import tracky
from tracky import Tracker


def test_design_example() -> None:
    text = Tracker("bytetrack", fps=30, max_unseen_s=2.0).explain()
    assert (
        "lifecycle\n"
        "  confirm_hits          1\n"
        "  max_unseen_s          2.0    (you; bytetrack uses 1.0)\n"
        "  max_tracks            1000\n"
    ) in text
    assert text.count("(you") == 1


def test_every_value_is_shown() -> None:
    config = tracky.presets.bytetrack()
    text = Tracker(config).explain()
    for part in (config.scores, config.motion, config.lifecycle, config.stages[0]):
        for name in part.__dataclass_fields__:
            assert f"  {name} " in text, name
    for expected in (
        "custom config",
        "same_class            True",
        "stages[0]",
        "stages[1]",
        "tracks                tentative, confirmed, lost",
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


def test_long_values_keep_a_space_before_the_mark() -> None:
    text = Tracker("bytetrack", max_unseen_s=1234567.0).explain()
    assert "1234567.0 (you; bytetrack uses 1.0)" in text
