"""The presets, and the `Tracker` overloads that repeat their options."""

import inspect
from functools import partial
from typing import Literal, get_args, get_overloads

import pytest

import tracky
from tracky import Config, ConfigError, Lifecycle, Match, ScoreLevels, Tracker, presets

SHARED = ["config", "fps", "invalid", "on_bad_time", "include"]


def test_sort() -> None:
    assert presets.sort() == Config(
        scores=ScoreLevels(strong=0.5, weak=0.5, new_track=0.5),
        stages=[Match(dets="strong", min_similarity=0.3)],
        lifecycle=Lifecycle(confirm_hits=2, max_unseen_s=0.0),
        same_class=True,
    )


def test_bytetrack() -> None:
    assert presets.bytetrack() == Config(
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.6),
        stages=[
            Match(dets="strong", min_similarity=0.2),
            Match(dets="weak", min_similarity=0.2),
        ],
        lifecycle=Lifecycle(confirm_hits=1, max_unseen_s=1.0),
        same_class=True,
    )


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
        confirm_hits=3,
        max_unseen_s=2,
        same_class=False,
    )
    assert config.scores == ScoreLevels(strong=0.7, weak=0.2, new_track=0.8)
    assert [s.min_similarity for s in config.stages] == [0.4, 0.4]
    assert config.lifecycle == Lifecycle(confirm_hits=3, max_unseen_s=2)
    assert config.same_class is False


def test_bytetrack_without_weak_level_has_one_stage() -> None:
    assert len(presets.bytetrack(weak_score=0.6).stages) == 1


@pytest.mark.parametrize("preset", [presets.sort, presets.bytetrack])
def test_options_are_keyword_only(preset: object) -> None:
    parameters = inspect.signature(preset).parameters.values()  # type: ignore[arg-type]
    assert all(p.kind is p.KEYWORD_ONLY for p in parameters)


def test_overloads_match_the_presets() -> None:
    overloads = [inspect.signature(f) for f in get_overloads(Tracker.__init__)]
    by_name = {
        get_args(annotation)[0]: signature
        for signature in overloads
        if (annotation := signature.parameters["config"].annotation)
        in [Literal["sort"], Literal["bytetrack"]]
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


@pytest.mark.parametrize("name", ["sort", "bytetrack"])
def test_tracker_by_name(name: str) -> None:
    assert Tracker(name).config == presets.PRESETS[name]()
    assert Tracker(name, max_unseen_s=3).config == presets.PRESETS[name](max_unseen_s=3)


def test_unknown_option_message() -> None:
    with pytest.raises(ConfigError) as error:
        Tracker("bytetrack", max_age=3)  # type: ignore[call-overload]
    assert str(error.value) == (
        "unknown option 'max_age' for preset 'bytetrack'. Allowed: strong_score, weak_score, "
        "new_track_score, min_iou, confirm_hits, max_unseen_s, same_class"
    )


def test_unknown_preset() -> None:
    with pytest.raises(ConfigError, match=r"unknown preset 'botsort'\. Allowed: bytetrack, sort"):
        Tracker("botsort")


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
    ],
)
def test_option_errors_name_the_option(name: str, options: dict[str, object], message: str) -> None:
    for build in (presets.PRESETS[name], partial(Tracker, name)):
        with pytest.raises(ConfigError) as error:
            build(**options)
        assert str(error.value) == message
