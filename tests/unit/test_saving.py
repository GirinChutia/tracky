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
    Config,
    ConfigError,
    ConstantVelocity,
    IoU,
    Lifecycle,
    Match,
    Score,
    ScoreLevels,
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
        max_tracks=draw(st.integers(1, 10**6)),
    )
    similarity = st.builds(
        lambda iou, scores: (
            Match(
                similarity=_multiply(IoU(iou), scores),
            ).similarity
        ),
        floats(0, 100),
        st.integers(0, 3),
    )

    def stage(dets: str) -> Match:
        return Match(
            dets=dets,
            # "confirmed" always exists, so every such stage is possible.
            tracks=[*draw(st.sets(st.sampled_from(["tentative", "lost"]))), "confirmed"],
            similarity=draw(similarity),
            min_similarity=draw(st.floats(0, 1, exclude_max=True)),
        )

    if weak < strong:
        dets = [draw(st.sampled_from(["weak", "any"]))]
        dets += draw(st.lists(st.sampled_from(["strong", "weak", "any"]), max_size=3))
    else:
        dets = draw(st.lists(st.sampled_from(["strong", "any"]), min_size=1, max_size=3))
    return Config(
        stages=[stage(d) for d in dets],
        scores=ScoreLevels(strong=strong, weak=weak, new_track=draw(floats(strong, 1))),
        motion=ConstantVelocity(
            position_noise=draw(floats(0, 1e6)),
            velocity_noise=draw(floats(0, 1e6)),
            detection_noise=draw(floats(1e-6, 1e6)),
            start_position_noise=draw(floats(1e-6, 1e6)),
            start_velocity_noise=draw(floats(0, 1e6)),
        ),
        lifecycle=lifecycle,
        same_class=draw(st.booleans()),
    )


def _multiply(first: IoU, scores: int) -> Any:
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
@pytest.mark.parametrize("preset", [presets.sort, presets.bytetrack])
def test_save_and_load(tmp_path: Path, name: str, preset: Any) -> None:
    config = preset()
    config.save(tmp_path / name)
    assert Config.load(tmp_path / name) == config
    assert Config.load(str(tmp_path / name)) == config


def test_file_holds_every_value() -> None:
    data = presets.bytetrack().to_dict()
    assert data["schema"] == 1
    assert set(data) == {"schema", "same_class", "scores", "motion", "lifecycle", "stages"}
    assert data["scores"] == {"strong": 0.6, "weak": 0.1, "new_track": 0.6}
    assert len(data["motion"]) == 5
    assert len(data["lifecycle"]) == 3
    assert data["stages"][1] == {
        "dets": "weak",
        "tracks": ["tentative", "confirmed", "lost"],
        "similarity": [{"type": "iou", "buffer": 0.0}],
        "min_similarity": 0.2,
    }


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
        (changed(["schema"], 2), "schema 2 is newer than this version"),
        (changed(["schema"], 0), "schema must be 1, got 0"),
        (changed(["schema"], 1.0), "schema must be 1, got 1.0"),
        (changed(["schema"], True), "schema must be 1, got True"),
        (changed(["extra"], 1), "^extra is not a known field"),
        (changed(["per_class"], {}), r"per_class is not a known field \(it comes in v0.2\)"),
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
            r"^stages\[0\].similarity\[0\].type must be 'iou' or 'score', got 'giou'",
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
        (changed(["stages", 1, "dets"], "strong"), "^scores has a weak level"),
    ],
)
def test_loading_is_strict(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Config.from_dict(data)


def test_newer_schema_is_reported_before_its_fields() -> None:
    with pytest.raises(ConfigError, match="newer"):
        Config.from_dict({"schema": 2, "something_new": 1})
