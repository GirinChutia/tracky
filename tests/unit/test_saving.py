"""Saving and loading configs."""

# Test helpers pass values of many types through.
# ruff: noqa: ANN401

import copy
import json
import tomllib
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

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
    _saving,
    presets,
)


def floats(low: float, high: float) -> st.SearchStrategy[float]:
    return st.floats(low, high, allow_nan=False)


@st.composite
def configs(draw: st.DrawFn) -> Config:
    strong = draw(floats(0, 1))
    weak = draw(st.one_of(st.just(strong), floats(0, strong)))
    lifecycle = Lifecycle(
        confirm_hits=draw(st.integers(1, 10**6)),
        max_unseen_s=draw(st.one_of(st.just(0.0), floats(0, 1e300))),
        new_track_max_iou=draw(st.floats(0, 1, exclude_min=True, allow_nan=False)),
        max_tracks=draw(st.integers(1, 10**6)),
        edge_margin=draw(st.floats(0, 0.5, exclude_max=True)),
        edge_unseen_s=draw(floats(0, 1e300)),
        fade_s=draw(floats(0, 1e300)),
        fade_to=draw(floats(0, 1)),
    )
    boxes = st.one_of(
        st.builds(IoU, floats(0, 100), st.sampled_from(["predicted", "last_seen"])),
        st.just(BBSI()),
        st.just(Appearance()),
    )
    similarity = st.builds(_multiply, boxes, st.integers(0, 3))
    direction = st.none() | st.builds(
        Direction,
        per_radian=floats(0, 10),
        steps=st.integers(1, 30),
        min_shift=floats(0, 100),
    )
    motion = draw(
        st.one_of(
            st.builds(
                ConstantVelocity,
                position_noise=floats(0, 1e6),
                velocity_noise=floats(0, 1e6),
                detection_noise=floats(1e-6, 1e6),
                start_position_noise=floats(1e-6, 1e6),
                start_velocity_noise=floats(0, 1e6),
                replay_gaps=st.booleans(),
            ),
            st.builds(AverageVelocity, steps=st.integers(1, 30)),
            st.just(Stationary()),
        )
    )
    # At most one of each kind, as the config allows.
    confidence = st.none() | st.builds(Confidence, weight=floats(0, 1))
    shape = st.none() | st.builds(Shape, weight=floats(0, 10))
    mahalanobis = (
        st.none() | st.builds(Mahalanobis, weight=floats(0, 10))
        if isinstance(motion, ConstantVelocity)
        else st.none()
    )
    prefer = st.tuples(
        direction,
        confidence,
        shape,
        mahalanobis,
        st.none() | st.builds(AppearanceFloor, max_distance=floats(0, 2), min_iou=floats(0, 0.99)),
        st.none() | st.builds(AppearanceBonus, weight=floats(0, 10), boost=floats(0, 2)),
    ).map(lambda kinds: [kind for kind in kinds if kind is not None])

    def stage(dets: str) -> Match:
        compared = draw(similarity)
        low = 1 / 3 if "BBSI" in repr(compared) else 0.0
        # Appearance cannot be combined with AppearanceFloor or AppearanceBonus.
        chosen = [draw(direction)] if "Appearance" in repr(compared) else draw(prefer)
        chosen = [preference for preference in chosen if preference is not None]
        return Match(
            dets=dets,
            # "confirmed" always exists, so every such stage is possible.
            tracks=[*draw(st.sets(st.sampled_from(["tentative", "lost"]))), "confirmed"],
            similarity=compared,
            min_similarity=draw(st.floats(low, 1, exclude_max=True)),
            min_similarity_per_tenfold=draw(floats(-1, 1)),
            prefer=chosen,
        )

    # A strong level that rises can leave weak detections, as a weak level does.
    strong_step = draw(floats(-1, 1))
    if weak < strong or strong_step > 0:
        dets = [draw(st.sampled_from(["weak", "any"]))]
        dets += draw(st.lists(st.sampled_from(["strong", "weak", "any"]), max_size=3))
    else:
        dets = draw(st.lists(st.sampled_from(["strong", "any"]), min_size=1, max_size=3))
    stages = [stage(d) for d in dets]
    return Config(
        stages=stages,
        scores=ScoreLevels(
            strong=strong,
            weak=weak,
            new_track=draw(floats(strong, 1)),
            strong_per_tenfold=strong_step,
            new_track_per_tenfold=draw(floats(-1, 1)),
        ),
        motion=motion,
        lifecycle=lifecycle,
        same_class=draw(st.booleans()),
        appearance=draw(
            st.builds(
                AppearanceMemory,
                keep=floats(0, 1),
                by_score=st.booleans(),
                refresh_s=floats(0, 10),
            )
        )
        if any(isinstance(p, AppearanceFloor | AppearanceBonus) for s in stages for p in s.prefer)
        or any("Appearance" in repr(stage.similarity) for stage in stages)
        else AppearanceMemory(),
    )


def _multiply(first: IoU | BBSI, scores: int) -> Any:
    result: Any = first
    for _ in range(scores):
        result = Score() * result
    return result


@settings(max_examples=200, deadline=None)
@given(configs())
def test_round_trip(config: Config) -> None:
    assert Config.from_dict(config.to_dict()) == config
    text = _saving.to_toml(config.to_dict())
    parsed = tomllib.loads(text)
    assert Config.from_dict(parsed) == config
    # repr tells 0.0 from -0.0 and int from float, where == does not.
    assert repr(parsed) == repr(config.to_dict())
    assert Config.from_dict(json.loads(json.dumps(config.to_dict()))) == config


@pytest.mark.parametrize("name", ["a.toml", "a.json", "A.TOML"])
@pytest.mark.parametrize("preset", list(presets.PRESETS.values()))
def test_save_and_load(tmp_path: Path, name: str, preset: Any) -> None:
    config = preset()
    config.save(tmp_path / name)
    assert Config.load(tmp_path / name) == config
    assert Config.load(str(tmp_path / name)) == config


def test_file_holds_every_value() -> None:
    data = presets.bytetrack().to_dict()
    assert data["schema"] == 4
    assert set(data) == {
        "schema",
        "same_class",
        "geometry",
        "scores",
        "motion",
        "lifecycle",
        "appearance",
        "per_class",
        "class_groups",
        "stages",
    }
    assert data["geometry"] == "axis_aligned"
    assert data["per_class"] == {}
    assert data["class_groups"] == []
    assert data["appearance"] == {"keep": 0.9, "by_score": False, "refresh_s": 1.0}
    assert data["scores"] == {
        "strong": 0.6,
        "weak": 0.1,
        "new_track": 0.6,
        "strong_per_tenfold": 0.0,
        "new_track_per_tenfold": 0.0,
    }
    assert data["motion"]["type"] == "constant_velocity"
    assert len(data["motion"]) == 11
    assert len(data["lifecycle"]) == 12
    assert data["motion"]["noise_by_score"] is False
    assert data["motion"]["noise_score_scale"] == 2.5
    assert data["motion"]["noise_score_floor"] == 0.25
    assert data["motion"]["freeze_lost_size"] is False
    assert data["lifecycle"]["new_track_max_iou"] == 0.5
    assert (data["lifecycle"]["fade_s"], data["lifecycle"]["fade_to"]) == (0.0, 0.5)
    assert data["lifecycle"]["reentry_unseen_s"] == 0.0
    assert data["lifecycle"]["reentry_margin"] == 0.0
    assert data["lifecycle"]["reentry_min_pan"] == 0.35
    assert data["lifecycle"]["reentry_pan_tau_s"] == 3.0
    assert data["stages"][1] == {
        "dets": "weak",
        "tracks": ["tentative", "confirmed"],
        "similarity": [{"type": "iou", "buffer": 0.0, "track_box": "predicted"}],
        "min_similarity": 0.5,
        "min_similarity_per_tenfold": 0.0,
        "prefer": [],
    }


def test_file_names_the_kind_of_each_block() -> None:
    ocsort = presets.ocsort().to_dict()
    direction = {"type": "direction", "per_radian": 0.2, "steps": 3, "min_shift": 1.0}
    assert ocsort["stages"][0]["prefer"] == [direction]
    assert ocsort["stages"][1]["similarity"][0]["track_box"] == "last_seen"
    assert presets.cbiou().to_dict()["motion"] == {"type": "average_velocity", "steps": 5}
    sfsort = presets.sfsort().to_dict()
    assert sfsort["motion"] == {"type": "stationary"}
    assert sfsort["stages"][0]["similarity"] == [{"type": "bbsi"}]


def test_appearance_term_round_trips(tmp_path: Path) -> None:
    config = presets.tracky(reid=True)
    data = config.to_dict()
    assert data["stages"][5]["similarity"] == [{"type": "appearance"}]
    for name in ("config.toml", "config.json"):
        path = tmp_path / name
        config.save(path)
        assert Config.load(path) == config
    weighted = Config(
        stages=[Match(similarity=Appearance() * Score())],
        scores=ScoreLevels(strong=0.6, weak=0.6),
    )
    assert Config.from_dict(weighted.to_dict()).stages[0].similarity == Appearance() * Score()


def test_height_overlap_and_confidence_round_trip(tmp_path: Path) -> None:
    config = Config(
        scores=ScoreLevels(strong=0.6, weak=0.1, new_track=0.7),
        stages=[
            Match(
                similarity=IoU() * HeightOverlap() * Score(),
                min_similarity=0.3,
                prefer=[Confidence(weight=0.4)],
            ),
            Match(dets="weak", similarity=IoU() * HeightOverlap(), min_similarity=0.3),
        ],
    )
    data = config.to_dict()
    assert data["stages"][0]["similarity"] == [
        {"type": "iou", "buffer": 0.0, "track_box": "predicted"},
        {"type": "height_overlap"},
        {"type": "score"},
    ]
    assert data["stages"][0]["prefer"] == [{"type": "confidence", "weight": 0.4}]
    for name in ("config.toml", "config.json"):
        path = tmp_path / name
        config.save(path)
        assert Config.load(path) == config
    assert config.to_dict() == Config.from_dict(data).to_dict()
    # The hybridsort preset also survives a round trip.
    hybrid = presets.hybridsort(appearance=True)
    for name in ("hybrid.toml", "hybrid.json"):
        path = tmp_path / name
        hybrid.save(path)
        assert Config.load(path) == hybrid


def test_shape_and_mahalanobis_round_trip(tmp_path: Path) -> None:
    config = Config(
        stages=[
            Match(
                dets="any",
                min_similarity=0.25,
                prefer=[Shape(weight=0.3), Mahalanobis(weight=0.4)],
            )
        ],
    )
    data = config.to_dict()
    assert data["stages"][0]["prefer"] == [
        {"type": "shape", "weight": 0.3},
        {"type": "mahalanobis", "weight": 0.4},
    ]
    for name in ("boost.toml", "boost.json"):
        path = tmp_path / name
        config.save(path)
        assert Config.load(path) == config
    assert config.to_dict() == Config.from_dict(data).to_dict()
    # The boosttrack preset also survives a round trip.
    boost = presets.boosttrack(appearance=True)
    for name in ("boosttrack.toml", "boosttrack.json"):
        path = tmp_path / name
        boost.save(path)
        assert Config.load(path) == boost


def test_track_aware_initialization_round_trips(tmp_path: Path) -> None:
    config = presets.tracktrack()
    data = config.to_dict()
    assert data["lifecycle"]["new_track_max_iou"] == 0.5
    for name in ("tracktrack.toml", "tracktrack.json"):
        path = tmp_path / name
        config.save(path)
        assert Config.load(path) == config


def test_per_class_and_class_groups_round_trip(tmp_path: Path) -> None:
    config = Config(
        stages=[Match(dets="any")],
        same_class=True,
        per_class={
            -1: ClassOverride(fade_s=0.0, fade_to=0.25),
            0: {"max_unseen_s": 3.0, "strong_score": 0.7, "new_track_score": 0.7},
            10: ClassOverride(
                strong_score=0.5,
                weak_score=0.2,
                new_track_score=0.8,
                confirm_hits=2,
                max_unseen_s=1.5,
                edge_unseen_s=0.3,
                fade_s=2.0,
                fade_to=0.4,
                new_track_max_iou=0.5,
            ),
        },
        class_groups=[[10, 0], [-1, 2]],
    )
    # The groups are sorted and ordered by their smallest class ID.
    assert config.class_groups == ((-1, 2), (0, 10))
    data = config.to_dict()
    assert list(data["per_class"]) == ["-1", "0", "10"]
    assert data["per_class"]["-1"] == {"fade_s": 0.0, "fade_to": 0.25}
    assert data["per_class"]["0"] == {
        "strong_score": 0.7,
        "new_track_score": 0.7,
        "max_unseen_s": 3.0,
    }
    assert data["class_groups"] == [[-1, 2], [0, 10]]
    for name in ("overrides.toml", "overrides.json"):
        path = tmp_path / name
        config.save(path)
        loaded = Config.load(path)
        assert loaded == config
        assert loaded.to_dict() == data
    text = _saving.to_toml(data)
    assert '"2"' not in text  # no class 2 here
    assert '"10" =' in text
    assert '"-1" =' in text
    reparsed = tomllib.loads(text)
    assert list(reparsed["per_class"]) == ["-1", "0", "10"]
    assert Config.from_dict(reparsed) == config


def test_schema_four_configs_without_the_p2_fields_still_load() -> None:
    data = presets.bytetrack().to_dict()
    for name in (
        "noise_by_score",
        "noise_score_scale",
        "noise_score_floor",
        "freeze_lost_size",
    ):
        del data["motion"][name]
    for name in (
        "reentry_unseen_s",
        "reentry_margin",
        "reentry_min_pan",
        "reentry_pan_tau_s",
    ):
        del data["lifecycle"][name]
    loaded = Config.from_dict(data)
    assert loaded == presets.bytetrack()
    assert loaded.motion == ConstantVelocity()
    assert loaded.lifecycle.reentry_unseen_s == 0.0


def test_schema_one_and_two_configs_still_load() -> None:
    data = presets.bytetrack().to_dict()
    data["schema"] = 1
    del data["per_class"]
    del data["class_groups"]
    del data["geometry"]
    loaded = Config.from_dict(data)
    assert loaded == presets.bytetrack()
    assert loaded.to_dict()["schema"] == 4
    as_toml = _saving.to_toml(data)
    parsed = tomllib.loads(as_toml)
    assert Config.from_dict(parsed) == presets.bytetrack()
    # Schema 2 already has per_class and class_groups, but no geometry.
    two = presets.bytetrack().to_dict()
    two["schema"] = 2
    del two["geometry"]
    assert Config.from_dict(two) == presets.bytetrack()
    # An oriented config round-trips and keeps its geometry.
    oriented = presets.bytetrack(geometry="oriented")
    assert oriented.to_dict()["geometry"] == "oriented"
    assert Config.from_dict(oriented.to_dict()) == oriented


def test_toml_strings_are_escaped() -> None:
    nasty = 'a"b\\c\n\t\x00\x1f\x7f é \U0001f600'
    text = f"x = {_saving._toml_value(nasty)}"
    assert tomllib.loads(text) == {"x": nasty}


@pytest.mark.parametrize("value", [1e-05, 1e16, 1.5e300, 5e-324, 0.1 + 0.2, -0.0, 7])
def test_toml_numbers_are_exact(value: float) -> None:
    assert repr(tomllib.loads(f"x = {_saving._toml_value(value)}")["x"]) == repr(value)


def test_suffix_must_be_known(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"must end in \.toml or \.json"):
        presets.sort().save(tmp_path / "tracker.yaml")
    assert not list(tmp_path.iterdir())
    with pytest.raises(ConfigError, match=r"must end in \.toml or \.json"):
        Config.load(tmp_path / "tracker")


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("a.toml", b"schema = "),
        ("a.json", b"{"),
        ("a.json", b"\xff"),
        ("a.json", b'{"schema": 1, "schema": 1}'),
        ("a.json", b"[1]"),
    ],
)
def test_broken_files(tmp_path: Path, name: str, content: bytes) -> None:
    (tmp_path / name).write_bytes(content)
    with pytest.raises(ConfigError):
        Config.load(tmp_path / name)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Config.load(tmp_path / "none.toml")


def changed(path: list[Any], value: Any = ...) -> dict[str, Any]:
    """Bytetrack's dict with one entry set, or removed if no value is given."""
    data = copy.deepcopy(presets.bytetrack().to_dict())
    table: Any = data
    for key in path[:-1]:
        table = table[key]
    if value is ...:
        del table[path[-1]]
    else:
        table[path[-1]] = value
    return data


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (changed(["schema"]), "schema is missing"),
        (changed(["schema"], 5), "schema 5 is newer than this version"),
        (changed(["schema"], 0), "schema must be 4, got 0"),
        (changed(["schema"], 1.0), "schema must be 4, got 1.0"),
        (changed(["schema"], True), "schema must be 4, got True"),
        (changed(["geometry"]), "geometry is missing"),
        (changed(["geometry"], "round"), "geometry must be 'axis_aligned' or 'oriented'"),
        (changed(["extra"], 1), "^extra is not a known field"),
        (changed(["per_class"], []), "^per_class must be a table"),
        (
            changed(["per_class"], {"2": {"unknown": 1}}),
            r"^per_class\[2\]\.unknown is not a known field",
        ),
        (
            changed(["per_class"], {"2": {}}),
            r"^per_class\[2\] must not be empty",
        ),
        (
            changed(["per_class"], {"2": {"max_unseen_s": None}}),
            r"^per_class\[2\]\.max_unseen_s must not be null",
        ),
        (
            changed(["per_class"], {"x": {"max_unseen_s": 1}}),
            r"^per_class key 'x' must be a whole class ID",
        ),
        (
            changed(["per_class"], {"02": {"max_unseen_s": 1}}),
            r"^per_class key '02' must be written as '2'",
        ),
        (
            changed(["per_class"], {"2.5": {"max_unseen_s": 1}}),
            r"^per_class key '2\.5' must be a whole class ID",
        ),
        (
            changed(["per_class"], {"2": {"max_unseen_s": -1.5}}),
            r"^per_class\[2\]\.max_unseen_s must be at least 0",
        ),
        (changed(["class_groups"], 1), "^class_groups must be a list"),
        (changed(["class_groups"], [1]), r"^class_groups\[0\] must be a list"),
        (changed(["same_class"]), "^same_class is missing"),
        (changed(["same_class"], 1), "^same_class must be a bool"),
        (changed(["scores"]), "^scores is missing"),
        (changed(["scores"], 3), "^scores must be a table"),
        (changed(["scores", "new_track"]), "^scores.new_track is missing"),
        (changed(["scores", "new_track"], None), "^scores.new_track must not be null"),
        (changed(["scores", "strong"], 2), "^scores.strong must be between 0 and 1"),
        (changed(["scores", "weak"], 0.9), "^scores.weak must not be above"),
        (changed(["motion", "detection_noise"], "x"), "^motion.detection_noise must be a number"),
        (changed(["motion", "noise"], 1), "^motion.noise is not a known field"),
        (changed(["lifecycle", "max_tracks"], 1.5), "^lifecycle.max_tracks must be a whole"),
        (
            changed(["lifecycle", "new_track_max_iou"]),
            "^lifecycle.new_track_max_iou is missing",
        ),
        (
            changed(["lifecycle", "new_track_max_iou"], 0),
            "^lifecycle.new_track_max_iou must be above 0 and at most 1",
        ),
        (changed(["stages"], {}), "^stages must be a list"),
        (changed(["stages"], []), "^stages must hold at least one Match"),
        (changed(["stages", 1], 3), r"^stages\[1\] must be a table"),
        (changed(["stages", 1, "min_similarity"]), r"^stages\[1\].min_similarity is missing"),
        (changed(["stages", 1, "min_similarity"], 2), r"^stages\[1\].min_similarity must be"),
        (changed(["stages", 0, "dets"], "x"), r"^stages\[0\].dets must be"),
        (changed(["stages", 0, "tracks"], "lost"), r"^stages\[0\].tracks must be a list"),
        (changed(["stages", 0, "similarity"], []), r"^stages\[0\].similarity needs exactly"),
        (changed(["stages", 0, "similarity"], {}), r"^stages\[0\].similarity must be a list"),
        (
            changed(["stages", 0, "similarity"], [{"type": "score"}]),
            r"^stages\[0\].similarity needs exactly one IoU",
        ),
        (
            changed(["stages", 0, "similarity", 0, "type"], "giou"),
            r"^stages\[0\].similarity\[0\].type must be 'iou', 'bbsi', 'score', "
            r"'appearance' or 'height_overlap', got 'giou'",
        ),
        (
            changed(["stages", 0, "similarity", 0, "type"]),
            r"^stages\[0\].similarity\[0\].type is missing",
        ),
        (
            changed(["stages", 0, "similarity", 0, "buffer"]),
            r"^stages\[0\].similarity\[0\].buffer is missing",
        ),
        (
            changed(["stages", 0, "similarity", 0, "buffer"], -1),
            r"^stages\[0\].similarity\[0\].buffer must be between",
        ),
        (
            changed(["stages", 0, "similarity"], [{"type": "score", "buffer": 1}]),
            r"^stages\[0\].similarity\[0\].buffer is not a known field",
        ),
        (changed(["stages", 1, "dets"], "strong"), "^scores can give weak detections"),
        (changed(["motion", "type"]), "^motion.type is missing"),
        (changed(["motion", "type"], "kalman"), "^motion.type must be 'constant_velocity', "),
        (changed(["motion", "type"], "stationary"), "^motion.position_noise is not a known field"),
        (changed(["motion", "replay_gaps"], 1), "^motion.replay_gaps must be a bool"),
        (changed(["scores", "strong_per_tenfold"]), "^scores.strong_per_tenfold is missing"),
        (changed(["lifecycle", "edge_margin"], 1), "^lifecycle.edge_margin must be at least 0"),
        (changed(["stages", 0, "prefer"]), r"^stages\[0\].prefer is missing"),
        (changed(["stages", 0, "prefer"], {}), r"^stages\[0\].prefer must be a list"),
        (
            changed(["stages", 0, "prefer"], [{"type": "speed"}]),
            r"^stages\[0\].prefer\[0\].type must be 'direction', 'confidence', 'shape', "
            r"'mahalanobis', 'appearance_floor' or 'appearance_bonus', got 'speed'",
        ),
        (
            changed(["stages", 0, "prefer"], [{"type": "direction", "per_radian": 1}]),
            r"^stages\[0\].prefer\[0\].steps is missing",
        ),
        (
            changed(
                ["stages", 0, "prefer"],
                [{"type": "direction", "per_radian": 1, "steps": 99, "min_shift": 0.3}],
            ),
            r"^stages\[0\].prefer\[0\].steps must be between 1 and 30",
        ),
        (
            changed(["stages", 0, "prefer"], [{"type": "direction", "per_radian": 1, "steps": 3}]),
            r"^stages\[0\].prefer\[0\].min_shift is missing",
        ),
        (
            changed(
                ["stages", 0, "prefer"],
                [{"type": "direction", "per_radian": 1, "steps": 3, "min_shift": 101}],
            ),
            r"^stages\[0\].prefer\[0\].min_shift must be between 0 and 100",
        ),
    ],
)
def test_loading_is_strict(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Config.from_dict(data)


def test_newer_schema_is_reported_before_its_fields() -> None:
    with pytest.raises(ConfigError, match="newer"):
        Config.from_dict({"schema": 5, "something_new": 1})
