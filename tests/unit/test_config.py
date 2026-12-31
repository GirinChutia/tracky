"""Config classes: what they accept, how they store it and what they reject."""

# Test helpers pass values of many types through.
# ruff: noqa: ANN401

import ast
import dataclasses
import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import tracky
from tracky import (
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
    Direction,
    HeightOverlap,
    IoU,
    Lifecycle,
    Mahalanobis,
    Match,
    Score,
    ScoreLevels,
    Shape,
    Stationary,
    config,
)

ONE_LEVEL = ScoreLevels(strong=0.5, weak=0.5)


def valid_config(**changes: Any) -> Config:
    return Config(**{"stages": [Match()], "scores": ONE_LEVEL} | changes)


def test_defaults() -> None:
    assert ScoreLevels() == ScoreLevels(strong=0.6, weak=0.1, new_track=0.6)
    assert Match() == Match(
        dets="strong",
        tracks=("tentative", "confirmed", "lost", "reentry"),
        similarity=IoU(buffer=0.0),
        min_similarity=0.2,
    )
    assert Lifecycle() == Lifecycle(confirm_hits=1, max_unseen_s=1.0, max_tracks=1000)
    assert ConstantVelocity() == ConstantVelocity(
        position_noise=0.35,
        velocity_noise=0.75,
        detection_noise=0.05,
        start_position_noise=0.05,
        start_velocity_noise=1.0,
    )
    assert valid_config().same_class is True


def test_every_new_block_is_off_by_default() -> None:
    assert (ScoreLevels().strong_per_tenfold, ScoreLevels().new_track_per_tenfold) == (0.0, 0.0)
    assert (Match().prefer, Match().min_similarity_per_tenfold) == ((), 0.0)
    assert (Lifecycle().edge_margin, Lifecycle().edge_unseen_s) == (0.0, 1.0)
    assert Lifecycle().new_track_max_iou == 1.0
    assert (
        Lifecycle().reentry_unseen_s,
        Lifecycle().reentry_margin,
        Lifecycle().reentry_min_pan,
        Lifecycle().reentry_pan_tau_s,
    ) == (0.0, 0.0, 0.35, 3.0)
    assert ConstantVelocity().replay_gaps is False
    assert ConstantVelocity().noise_by_score is False
    assert ConstantVelocity().noise_score_scale == 2.5
    assert ConstantVelocity().noise_score_floor == 0.25
    assert ConstantVelocity().freeze_lost_size is False
    assert IoU().track_box == "predicted"
    assert Direction() == Direction(per_radian=0.2, steps=3, min_shift=1.0)
    assert Direction(min_shift=0).min_shift == 0.0
    assert Confidence() == Confidence(weight=0.2)
    assert Shape() == Shape(weight=0.25)
    assert Mahalanobis() == Mahalanobis(weight=0.25)
    assert AverageVelocity() == AverageVelocity(steps=5)
    assert ClassOverride() == ClassOverride(
        strong_score=None,
        weak_score=None,
        new_track_score=None,
        confirm_hits=None,
        max_unseen_s=None,
        edge_unseen_s=None,
        fade_s=None,
        fade_to=None,
        new_track_max_iou=None,
    )
    assert valid_config().per_class == ()
    assert valid_config().class_groups == ()


@pytest.mark.parametrize("motion", [ConstantVelocity(), AverageVelocity(), Stationary()])
def test_every_motion_model_is_accepted(motion: Any) -> None:
    assert valid_config(motion=motion).motion == motion


def test_bbsi_stands_in_for_iou() -> None:
    stage = Match(similarity=Score() * BBSI(), min_similarity=1 / 3)
    assert stage.similarity == BBSI() * Score()
    assert repr(stage.similarity) == "BBSI() * Score()"


def test_iou_repr_shows_only_an_unusual_track_box() -> None:
    assert repr(IoU(0.1)) == "IoU(buffer=0.1)"
    assert repr(IoU(track_box="last_seen")) == "IoU(buffer=0.0, track_box='last_seen')"


def test_prefer_is_stored_as_a_tuple() -> None:
    stage = Match(prefer=[Direction()])
    assert stage.prefer == (Direction(),)
    assert hash(stage) == hash(Match(prefer=(Direction(),)))


@pytest.mark.parametrize("step", ["strong_per_tenfold", "new_track_per_tenfold"])
def test_a_score_step_allows_new_track_below_strong(step: str) -> None:
    levels = ScoreLevels(strong=0.8, new_track=0.7, **{step: 0.1})
    assert (levels.strong, levels.new_track) == (0.8, 0.7)


def test_a_rising_strong_level_can_leave_weak_detections() -> None:
    levels = ScoreLevels(strong=0.5, weak=0.5, strong_per_tenfold=0.1)
    valid_config(stages=[Match(), Match(dets="weak")], scores=levels)
    falling = ScoreLevels(strong=0.5, weak=0.5, strong_per_tenfold=-0.1)
    with pytest.raises(ConfigError, match="so there are none"):
        valid_config(stages=[Match(), Match(dets="weak")], scores=falling)


def test_lost_tracks_can_exist_only_near_the_edge() -> None:
    stages = [Match(tracks=("lost",))]
    valid_config(stages=stages, lifecycle=Lifecycle(max_unseen_s=0, edge_margin=0.1))
    with pytest.raises(ConfigError, match="matches only lost tracks"):
        valid_config(
            stages=stages,
            lifecycle=Lifecycle(max_unseen_s=0, edge_margin=0.1, edge_unseen_s=0),
        )


def test_new_track_max_iou_is_in_the_open_closed_unit_interval() -> None:
    for value in (0.0, -0.1, 1.1):
        with pytest.raises(
            ConfigError,
            match=r"Lifecycle.new_track_max_iou must be above 0 and at most 1",
        ):
            Lifecycle(new_track_max_iou=value)
    for value in (float("nan"), float("inf")):
        with pytest.raises(ConfigError, match=r"Lifecycle.new_track_max_iou must be finite"):
            Lifecycle(new_track_max_iou=value)
    assert Lifecycle(new_track_max_iou=0.5).new_track_max_iou == 0.5
    assert Lifecycle(new_track_max_iou=1).new_track_max_iou == 1.0


def test_new_track_follows_strong() -> None:
    assert ScoreLevels(strong=0.8).new_track == 0.8
    assert ScoreLevels(strong=0.8, new_track=0.9).new_track == 0.9


@pytest.mark.parametrize(
    "cls",
    [
        Config,
        ScoreLevels,
        Match,
        Lifecycle,
        ConstantVelocity,
        AverageVelocity,
        Stationary,
        Direction,
        IoU,
        BBSI,
        Appearance,
        HeightOverlap,
        Score,
        ClassOverride,
        Confidence,
        Shape,
        Mahalanobis,
    ],
)
def test_frozen_and_slotted(cls: type) -> None:
    value = valid_config() if cls is Config else cls()
    assert not hasattr(value, "__dict__")
    for field in dataclasses.fields(value):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(value, field.name, getattr(value, field.name))


@pytest.mark.parametrize(
    "cls",
    [
        Config,
        ScoreLevels,
        Match,
        Lifecycle,
        ConstantVelocity,
        AverageVelocity,
        Stationary,
        Direction,
        ClassOverride,
        Confidence,
        Shape,
        Mahalanobis,
    ],
)
def test_keyword_only(cls: type) -> None:
    parameters = inspect.signature(cls).parameters.values()
    assert all(p.kind is p.KEYWORD_ONLY for p in parameters)


def test_iou_buffer_may_be_positional() -> None:
    assert IoU(0.3) == IoU(buffer=0.3)


def test_every_class_and_field_is_documented() -> None:
    classes = [n for n in ast.parse(inspect.getsource(config)).body if isinstance(n, ast.ClassDef)]
    assert len(classes) >= 8
    for node in classes:
        assert ast.get_docstring(node), node.name
        for before, after in zip(node.body, [*node.body[1:], None], strict=True):
            if isinstance(before, ast.AnnAssign):
                value = after.value if isinstance(after, ast.Expr) else None
                documented = isinstance(value, ast.Constant) and isinstance(value.value, str)
                assert documented, f"{node.name}.{ast.unparse(before.target)}"


def test_ints_and_numpy_numbers_are_stored_as_plain_numbers() -> None:
    levels = ScoreLevels(strong=1, weak=np.float32(0.5))
    assert [type(v) for v in (levels.strong, levels.weak, levels.new_track)] == [float] * 3
    lifecycle = Lifecycle(confirm_hits=np.int64(3), max_unseen_s=2, max_tracks=np.int32(5))
    assert type(lifecycle.confirm_hits) is type(lifecycle.max_tracks) is int
    assert type(lifecycle.max_unseen_s) is float
    assert Lifecycle(max_unseen_s=2) == Lifecycle(max_unseen_s=2.0)


def test_sequences_are_stored_as_tuples_in_a_fixed_order() -> None:
    stage = Match(tracks=["lost", "tentative"])
    assert stage.tracks == ("tentative", "lost")
    built = valid_config(stages=[stage])
    assert built.stages == (stage,)
    assert hash(built) == hash(valid_config(stages=(stage,)))


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: ScoreLevels(strong=1.5), "ScoreLevels.strong must be between 0 and 1, got 1.5"),
        (lambda: ScoreLevels(weak=-0.1), "ScoreLevels.weak must be between 0 and 1, got -0.1"),
        (lambda: ScoreLevels(strong=True), "ScoreLevels.strong must be a number, got True"),
        (lambda: ScoreLevels(strong=np.True_), "ScoreLevels.strong must be a number"),
        (lambda: ScoreLevels(strong="0.5"), "ScoreLevels.strong must be a number, got '0.5'"),
        (lambda: ScoreLevels(strong=float("nan")), "ScoreLevels.strong must be finite, got nan"),
        (lambda: ScoreLevels(weak=0.7), "ScoreLevels.weak must not be above"),
        (lambda: ScoreLevels(new_track=0.5), "ScoreLevels.new_track must not be below"),
        (lambda: ScoreLevels(new_track=1.5), "ScoreLevels.new_track must be between 0 and 1"),
        (lambda: IoU(-0.1), "IoU.buffer must be between 0 and 100, got -0.1"),
        (lambda: IoU(float("inf")), "IoU.buffer must be finite"),
        (lambda: Match(dets="all"), "Match.dets must be 'strong', 'weak' or 'any', got 'all'"),
        (lambda: Match(tracks="lost"), "Match.tracks must be a list or tuple"),
        (lambda: Match(tracks=()), "Match.tracks must hold one or more"),
        (lambda: Match(tracks=("new",)), "Match.tracks must hold one or more"),
        (lambda: Match(tracks=("lost", "lost")), "each once"),
        (lambda: Match(similarity=0.5), "Match.similarity must be a Similarity"),
        (
            lambda: Match(similarity=Score()),
            "Match.similarity needs exactly one IoU, BBSI or Appearance",
        ),
        (
            lambda: Match(similarity=Score() * Score()),
            "needs exactly one IoU, BBSI or Appearance",
        ),
        (
            lambda: Match(similarity=IoU() * IoU()),
            "needs exactly one IoU, BBSI or Appearance",
        ),
        (
            lambda: Match(similarity=IoU() * Score() * IoU()),
            "needs exactly one IoU, BBSI or Appearance",
        ),
        (lambda: Match(min_similarity=1.0), "Match.min_similarity must be at least 0 and below 1"),
        (lambda: Match(min_similarity=-0.1), "Match.min_similarity must be at least 0"),
        (lambda: Lifecycle(confirm_hits=0), "Lifecycle.confirm_hits must be between 1 and"),
        (lambda: Lifecycle(confirm_hits=2.0), "Lifecycle.confirm_hits must be a whole number"),
        (lambda: Lifecycle(confirm_hits=True), "Lifecycle.confirm_hits must be a whole number"),
        (lambda: Lifecycle(max_tracks=0), "Lifecycle.max_tracks must be between 1 and"),
        (lambda: Lifecycle(max_tracks=10**7), "Lifecycle.max_tracks must be between 1 and"),
        (lambda: Lifecycle(max_unseen_s=-1), "Lifecycle.max_unseen_s must be at least 0"),
        (lambda: Lifecycle(max_unseen_s=10**400), "Lifecycle.max_unseen_s must be finite"),
        (lambda: ConstantVelocity(position_noise=-1), "ConstantVelocity.position_noise must be"),
        (lambda: ConstantVelocity(detection_noise=0), "ConstantVelocity.detection_noise must be"),
        (lambda: ConstantVelocity(start_position_noise=0), "start_position_noise must be"),
        (lambda: ConstantVelocity(velocity_noise=1e7), "ConstantVelocity.velocity_noise must be"),
        (lambda: valid_config(stages=[]), "Config.stages must hold at least one Match"),
        (lambda: valid_config(stages=Match()), "Config.stages must be a list or tuple"),
        (lambda: valid_config(stages=[Match(), IoU()]), r"Config.stages\[1\] must be a Match"),
        (lambda: valid_config(scores=None), "Config.scores must be a ScoreLevels"),
        (lambda: valid_config(motion={}), "Config.motion must be a ConstantVelocity"),
        (lambda: valid_config(lifecycle=1), "Config.lifecycle must be a Lifecycle"),
        (lambda: valid_config(same_class=1), "Config.same_class must be a bool"),
        (lambda: IoU(track_box="last"), "IoU.track_box must be 'predicted' or 'last_seen'"),
        (
            lambda: Match(similarity=IoU() * BBSI()),
            "needs exactly one IoU, BBSI or Appearance",
        ),
        (
            lambda: Match(similarity=BBSI()),
            "min_similarity must be at least 1/3 with BBSI, got 0.2",
        ),
        (lambda: Match(min_similarity_per_tenfold=2), "per_tenfold must be between -1 and 1"),
        (lambda: Match(prefer=Direction()), "Match.prefer must be a list or tuple"),
        (lambda: Match(prefer=[IoU()]), r"Match.prefer\[0\] must be a Direction"),
        (lambda: Match(prefer=[Direction()] * 2), "Match.prefer can hold only one Direction"),
        (
            lambda: Match(prefer=[Confidence()] * 2),
            "Match.prefer can hold only one Confidence",
        ),
        (lambda: Confidence(weight=-0.1), "Confidence.weight must be between 0 and 1, got -0.1"),
        (lambda: Confidence(weight=1.1), "Confidence.weight must be between 0 and 1, got 1.1"),
        (lambda: Confidence(weight=float("nan")), "Confidence.weight must be finite"),
        (lambda: Shape(weight=-0.1), "Shape.weight must be between 0 and 10, got -0.1"),
        (lambda: Shape(weight=10.1), "Shape.weight must be between 0 and 10, got 10.1"),
        (lambda: Match(prefer=[Shape()] * 2), "Match.prefer can hold only one Shape"),
        (
            lambda: Mahalanobis(weight=-0.1),
            "Mahalanobis.weight must be between 0 and 10, got -0.1",
        ),
        (
            lambda: Mahalanobis(weight=10.1),
            "Mahalanobis.weight must be between 0 and 10, got 10.1",
        ),
        (
            lambda: Match(prefer=[Mahalanobis()] * 2),
            "Match.prefer can hold only one Mahalanobis",
        ),
        (
            lambda: valid_config(stages=[Match(prefer=[Mahalanobis()])], motion=AverageVelocity()),
            "Mahalanobis needs ConstantVelocity motion",
        ),
        (
            lambda: valid_config(stages=[Match(prefer=[Mahalanobis()])], motion=Stationary()),
            "Mahalanobis needs ConstantVelocity motion",
        ),
        (lambda: Direction(per_radian=11), "Direction.per_radian must be between 0 and 10"),
        (lambda: Direction(steps=31), "Direction.steps must be between 1 and 30, got 31"),
        (
            lambda: IoU() * HeightOverlap() * HeightOverlap(),
            "only one HeightOverlap, got 2",
        ),
        (
            lambda: Appearance() * HeightOverlap(),
            "HeightOverlap cannot be combined with Appearance",
        ),
        (
            lambda: Match(similarity=HeightOverlap()),
            "Match.similarity needs exactly one IoU, BBSI or Appearance",
        ),
        (lambda: AverageVelocity(steps=0), "AverageVelocity.steps must be between 1 and 30"),
        (lambda: AverageVelocity(steps=2.0), "AverageVelocity.steps must be a whole number"),
        (lambda: ConstantVelocity(replay_gaps=1), "ConstantVelocity.replay_gaps must be a bool"),
        (lambda: ScoreLevels(strong_per_tenfold=-2), "strong_per_tenfold must be between -1 and 1"),
        (lambda: ScoreLevels(new_track_per_tenfold=2), "new_track_per_tenfold must be between"),
        (lambda: Lifecycle(edge_margin=0.5), "Lifecycle.edge_margin must be at least 0 and below"),
        (lambda: Lifecycle(edge_unseen_s=-1), "Lifecycle.edge_unseen_s must be at least 0"),
        (lambda: Lifecycle(reentry_unseen_s=-1), "Lifecycle.reentry_unseen_s must be at least 0"),
        (
            lambda: Lifecycle(reentry_margin=0.5),
            "Lifecycle.reentry_margin must be at least 0 and below",
        ),
        (lambda: Lifecycle(reentry_min_pan=-1), "Lifecycle.reentry_min_pan must be at least 0"),
        (lambda: Lifecycle(reentry_pan_tau_s=0), "Lifecycle.reentry_pan_tau_s must be above 0"),
        (
            lambda: ConstantVelocity(noise_by_score=1),
            "ConstantVelocity.noise_by_score must be a bool",
        ),
        (
            lambda: ConstantVelocity(noise_score_scale=0),
            "ConstantVelocity.noise_score_scale must be above 0",
        ),
        (
            lambda: ConstantVelocity(noise_score_floor=0),
            "ConstantVelocity.noise_score_floor must be above 0",
        ),
        (
            lambda: ConstantVelocity(freeze_lost_size=1),
            "ConstantVelocity.freeze_lost_size must be a bool",
        ),
    ],
    ids=range(80),
)
def test_rejects(build: Callable[[], object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        build()


def test_appearance_is_a_similarity_measure() -> None:
    assert repr(Appearance()) == "Appearance()"
    assert Score() * Appearance() == Appearance() * Score()
    assert repr(Score() * Appearance()) == "Appearance() * Score()"
    stage = Match(similarity=Appearance(), min_similarity=0.0)
    assert stage.similarity == Appearance()
    assert Match(similarity=Score() * Appearance(), prefer=[Direction()]).similarity == (
        Appearance() * Score()
    )
    # An Appearance term uses the appearance memory.
    config = Config(
        stages=[stage],
        scores=ONE_LEVEL,
        appearance=AppearanceMemory(keep=0.5),
    )
    assert config.appearance == AppearanceMemory(keep=0.5)
    # A product can only multiply Appearance with Score and at most one measure.
    with pytest.raises(ConfigError, match="exactly one IoU, BBSI or Appearance"):
        Match(similarity=Appearance() * IoU())
    with pytest.raises(ConfigError, match="exactly one IoU, BBSI or Appearance"):
        Match(similarity=Appearance() * Appearance())


@pytest.mark.parametrize("preference", [AppearanceFloor(), AppearanceBonus()])
def test_appearance_rejects_floor_and_bonus(preference: Any) -> None:
    with pytest.raises(ConfigError, match="already matches by appearance"):
        Match(similarity=Appearance(), prefer=[preference])
    with pytest.raises(ConfigError, match="already matches by appearance"):
        Match(similarity=Appearance() * Score(), prefer=[preference])


def test_config_error_is_a_value_error() -> None:
    assert issubclass(ConfigError, ValueError)


def test_weak_level_needs_a_stage() -> None:
    with pytest.raises(ConfigError) as error:
        Config(stages=[Match()])
    assert str(error.value) == (
        "Config.scores can give weak detections, but no stage matches weak detections. "
        "Add Match(dets='weak') or set ScoreLevels.weak equal to strong and "
        "strong_per_tenfold to 0"
    )
    Config(stages=[Match(dets="any")])
    Config(stages=[Match(), Match(dets="weak")])


def test_a_rising_strong_level_needs_a_weak_stage_even_without_a_weak_level() -> None:
    # Strong rises above weak, so detections between them would be lost.
    rising = ScoreLevels(strong=0.5, weak=0.5, strong_per_tenfold=0.1)
    with pytest.raises(ConfigError, match="can give weak detections, but no stage"):
        valid_config(stages=[Match()], scores=rising)
    valid_config(stages=[Match(), Match(dets="weak")], scores=rising)


def test_a_falling_strong_level_never_loses_detections() -> None:
    # Strong cannot fall below weak, so with equal levels nothing is weak.
    falling = ScoreLevels(strong=0.5, weak=0.5, strong_per_tenfold=-0.1)
    assert valid_config(stages=[Match()], scores=falling).scores == falling


def test_weak_stage_needs_a_weak_level() -> None:
    with pytest.raises(ConfigError, match=r"stages\[1\] matches weak detections"):
        valid_config(stages=[Match(), Match(dets="weak")])
    valid_config(stages=[Match(dets="any")])


@pytest.mark.parametrize(
    ("state", "lifecycle"),
    [("lost", Lifecycle(max_unseen_s=0)), ("tentative", Lifecycle(confirm_hits=1))],
)
def test_stage_needs_tracks_that_can_exist(state: str, lifecycle: Lifecycle) -> None:
    stage = Match(tracks=(state,))
    with pytest.raises(ConfigError, match=rf"stages\[0\] matches only {state} tracks"):
        valid_config(stages=[stage], lifecycle=lifecycle)
    valid_config(stages=[stage], lifecycle=Lifecycle(confirm_hits=2, max_unseen_s=1))


def test_reentry_stage_needs_reentry_turned_on() -> None:
    stage = Match(tracks=("reentry",))
    with pytest.raises(ConfigError, match=r"stages\[0\] matches only reentry tracks"):
        valid_config(stages=[stage], lifecycle=Lifecycle(reentry_unseen_s=0.0))
    valid_config(stages=[stage], lifecycle=Lifecycle(reentry_unseen_s=8.0))


def test_products_work_in_any_order() -> None:
    assert IoU(0.1) * Score() == Score() * IoU(0.1)
    assert Match(similarity=Score() * IoU()) == Match(similarity=IoU() * Score())
    longer = Score() * IoU() * Score()
    assert longer == Score() * (Score() * IoU())
    assert Match(similarity=longer).similarity == longer
    assert repr(Score() * IoU(0.1)) == "IoU(buffer=0.1) * Score()"


def test_height_overlap_is_a_spatial_factor() -> None:
    assert repr(HeightOverlap()) == "HeightOverlap()"
    assert IoU() * HeightOverlap() == HeightOverlap() * IoU()
    assert repr(IoU() * HeightOverlap() * Score()) == (
        "IoU(buffer=0.0) * HeightOverlap() * Score()"
    )
    assert repr(Score() * HeightOverlap() * BBSI()) == "BBSI() * HeightOverlap() * Score()"
    stage = Match(similarity=IoU(track_box="last_seen") * HeightOverlap())
    assert stage.similarity == IoU(track_box="last_seen") * HeightOverlap()
    assert Match(similarity=HeightOverlap() * BBSI(), min_similarity=1 / 3).similarity == (
        BBSI() * HeightOverlap()
    )


def test_confidence_is_a_preference() -> None:
    stage = Match(prefer=[Confidence(), Direction()])
    assert stage.prefer == (Confidence(), Direction())
    assert hash(stage) == hash(Match(prefer=(Confidence(), Direction())))
    assert Match(similarity=Appearance(), prefer=[Confidence()]).prefer == (Confidence(),)


def test_shape_and_mahalanobis_are_preferences() -> None:
    shape = Shape(weight=0.3)
    mahalanobis = Mahalanobis(weight=0.4)
    stage = Match(prefer=[shape, mahalanobis])
    assert stage.prefer == (shape, mahalanobis)
    assert hash(stage) == hash(Match(prefer=(shape, mahalanobis)))
    # Like Direction and Confidence, they are allowed with an Appearance stage.
    assert Match(similarity=Appearance(), prefer=[shape, mahalanobis]).prefer == (
        shape,
        mahalanobis,
    )
    # With ConstantVelocity motion, Mahalanobis is allowed.
    assert valid_config(stages=[Match(prefer=[mahalanobis])]).stages[0].prefer == (mahalanobis,)


@pytest.mark.parametrize("other", [2, None, "score"])
def test_product_with_other_things(other: object) -> None:
    with pytest.raises(TypeError):
        IoU() * other  # type: ignore[operator]


def test_per_class_is_stored_as_a_sorted_hashable_tuple() -> None:
    override = ClassOverride(max_unseen_s=3)
    config = valid_config(
        per_class={
            2: {"max_unseen_s": 3.0},
            1: ClassOverride(confirm_hits=2),
        }
    )
    assert config.per_class == ((1, ClassOverride(confirm_hits=2)), (2, override))
    assert hash(config) == hash(
        valid_config(
            per_class=(
                (2, override),
                (1, ClassOverride(confirm_hits=2)),
            )
        )
    )
    assert type(config.per_class) is tuple
    assert type(config.per_class[0]) is tuple
    assert type(config.per_class[0][0]) is int
    assert type(config.per_class[0][1]) is ClassOverride
    assert config.per_class[1][1].max_unseen_s == 3.0
    assert dataclasses.replace(config, per_class=()).per_class == ()
    # An override equal to the global value is kept as explicit pinning.
    pinned = valid_config(per_class={3: ClassOverride(weak_score=0.5, fade_s=0.0)})
    assert pinned.per_class == ((3, ClassOverride(weak_score=0.5, fade_s=0.0)),)


def test_class_groups_are_sorted_and_canonical() -> None:
    config = valid_config(class_groups=[[5, 2], [9, 1, 4]])
    assert config.class_groups == ((1, 4, 9), (2, 5))
    assert hash(config) == hash(valid_config(class_groups=((2, 5), (4, 1, 9))))
    assert valid_config(class_groups=()).class_groups == ()


def test_per_class_and_class_groups_reject_bad_input() -> None:
    cases: list[tuple[Callable[[], object], str]] = [
        (lambda: valid_config(per_class={2: {}}), "must not be empty"),
        (lambda: valid_config(per_class={2: ClassOverride()}), "must not be empty"),
        (
            lambda: valid_config(per_class={2: {"unknown": 1}}),
            r"Config\.per_class\[2\]\.unknown is not a known field",
        ),
        (
            lambda: valid_config(per_class={2: {"max_unseen_s": None}}),
            r"Config\.per_class\[2\]\.max_unseen_s must not be null",
        ),
        (lambda: valid_config(per_class={"2": {"max_unseen_s": 1}}), "whole number"),
        (lambda: valid_config(per_class={True: {"max_unseen_s": 1}}), "whole number"),
        (
            lambda: valid_config(per_class={16_777_217: {"max_unseen_s": 1}}),
            "between -16777216 and 16777216",
        ),
        (
            lambda: valid_config(
                per_class=[(1, ClassOverride(max_unseen_s=1)), (1, ClassOverride(confirm_hits=2))]
            ),
            "holds class 1 more than once",
        ),
        (lambda: valid_config(per_class=[1]), "pair"),
        (lambda: valid_config(per_class=[(1, 2)]), "ClassOverride or a mapping"),
        (
            lambda: valid_config(per_class={1: ClassOverride(strong_score=1.5)}),
            "strong_score must be between 0 and 1",
        ),
        (
            lambda: valid_config(per_class={1: ClassOverride(weak_score=-0.1)}),
            "weak_score must be between 0 and 1",
        ),
        (
            lambda: valid_config(per_class={1: ClassOverride(new_track_score=1.5)}),
            "new_track_score must be between 0 and 1",
        ),
        (
            lambda: valid_config(per_class={1: ClassOverride(confirm_hits=0)}),
            "confirm_hits must be between 1 and",
        ),
        (
            lambda: valid_config(per_class={1: ClassOverride(confirm_hits=1.5)}),
            "confirm_hits must be a whole number",
        ),
        (
            lambda: valid_config(per_class={1: ClassOverride(max_unseen_s=-1)}),
            "max_unseen_s must be at least 0",
        ),
        (
            lambda: valid_config(per_class={1: ClassOverride(edge_unseen_s=float("inf"))}),
            "edge_unseen_s must be finite",
        ),
        (
            lambda: valid_config(per_class={1: ClassOverride(fade_s=float("nan"))}),
            "fade_s must be finite",
        ),
        (
            lambda: valid_config(per_class={1: ClassOverride(fade_to=1.1)}),
            "fade_to must be between 0 and 1",
        ),
        (
            lambda: valid_config(per_class={1: ClassOverride(new_track_max_iou=0)}),
            "new_track_max_iou must be above 0 and at most 1",
        ),
        (
            lambda: valid_config(per_class={1: ClassOverride(new_track_max_iou=float("nan"))}),
            "new_track_max_iou must be finite",
        ),
        (
            lambda: valid_config(per_class={1: ClassOverride(strong_score=0.6, weak_score=0.7)}),
            r"Config\.per_class\[1\]\.weak_score must not be above",
        ),
        (
            lambda: valid_config(per_class={1: ClassOverride(strong_score=0.8)}),
            r"Config\.per_class\[1\]\.new_track_score must not be below",
        ),
        (lambda: valid_config(class_groups=[1]), r"class_groups\[0\] must be a list or tuple"),
        (lambda: valid_config(class_groups=[[1]]), "at least 2 class IDs"),
        (lambda: valid_config(class_groups=[("1", 2)]), "whole number"),
        (lambda: valid_config(class_groups=[[1, 1]]), "holds class 1 more than once"),
        (lambda: valid_config(class_groups=[[1, 2], [2, 3]]), "class 2 appears in more than one"),
        (
            lambda: valid_config(same_class=False, class_groups=[[1, 2]]),
            "Config.class_groups requires same_class=True; with same_class=False every class "
            "already matches",
        ),
    ]
    for build, message in cases:
        with pytest.raises(ConfigError, match=message):
            build()


def test_per_class_scores_need_a_weak_stage_when_they_can_give_weak() -> None:
    levels = ScoreLevels(strong=0.5, weak=0.5, new_track=0.5)
    high = ClassOverride(strong_score=0.8, weak_score=0.5, new_track_score=0.8)
    with pytest.raises(ConfigError, match="can give weak detections"):
        valid_config(stages=[Match()], scores=levels, per_class={1: high})
    valid_config(stages=[Match(), Match(dets="weak")], scores=levels, per_class={1: high})
    no_weak = ClassOverride(strong_score=0.8, weak_score=0.8, new_track_score=0.8)
    valid_config(stages=[Match()], scores=levels, per_class={1: no_weak})


def test_per_class_confirm_hits_and_lost_limits_make_states_possible() -> None:
    lifecycle = Lifecycle(confirm_hits=1, max_unseen_s=0)
    with pytest.raises(ConfigError, match="matches only tentative"):
        valid_config(
            stages=[Match(tracks=("tentative",))],
            lifecycle=lifecycle,
            per_class={1: ClassOverride(confirm_hits=1)},
        )
    valid_config(
        stages=[Match(tracks=("tentative",))],
        lifecycle=lifecycle,
        per_class={1: ClassOverride(confirm_hits=2)},
    )
    with pytest.raises(ConfigError, match="matches only lost"):
        valid_config(
            stages=[Match(tracks=("lost",))],
            lifecycle=lifecycle,
            per_class={1: ClassOverride(max_unseen_s=0)},
        )
    valid_config(
        stages=[Match(tracks=("lost",))],
        lifecycle=lifecycle,
        per_class={1: ClassOverride(max_unseen_s=2)},
    )
    edged = Lifecycle(confirm_hits=1, max_unseen_s=0, edge_margin=0.1, edge_unseen_s=0)
    with pytest.raises(ConfigError, match="matches only lost"):
        valid_config(
            stages=[Match(tracks=("lost",))],
            lifecycle=edged,
            per_class={1: ClassOverride(edge_unseen_s=0)},
        )
    valid_config(
        stages=[Match(tracks=("lost",))],
        lifecycle=edged,
        per_class={1: ClassOverride(edge_unseen_s=0.5)},
    )


def test_fade_to_override_is_allowed_without_fade_seconds() -> None:
    config = valid_config(per_class={1: ClassOverride(fade_s=0.0, fade_to=0.2)})
    assert config.per_class == ((1, ClassOverride(fade_s=0.0, fade_to=0.2)),)


def test_exports() -> None:
    assert all(hasattr(tracky, name) for name in tracky.__all__)
    assert "ClassOverride" in config.__all__
    assert "ClassOverride" in tracky.__all__
    assert "Custom" in config.__all__
    assert "Custom" in tracky.__all__
    assert "calibrate" in tracky.__all__
    assert callable(tracky.calibrate)
