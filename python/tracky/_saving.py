"""Configs as dicts, TOML and JSON.

Loading is as strict as creating: every field must be there, and no other.
Errors name the full path of the field, such as ``stages[1].min_similarity``.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar, cast

from tracky.config import (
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
    Product,
    Score,
    ScoreLevels,
    Shape,
    Similarity,
    Stationary,
    uses_custom,
)

SCHEMA = 4

_Built = TypeVar("_Built")

_TABLES = ("scores", "motion", "lifecycle", "appearance")
_PLAIN_TABLES: dict[str, type] = {
    "scores": ScoreLevels,
    "lifecycle": Lifecycle,
    "appearance": AppearanceMemory,
}
# Blocks of which there are several kinds are tables with a "type".
_MOTIONS: dict[str, type] = {
    "constant_velocity": ConstantVelocity,
    "average_velocity": AverageVelocity,
    "stationary": Stationary,
}
_TERMS: dict[str, type] = {
    "iou": IoU,
    "bbsi": BBSI,
    "score": Score,
    "appearance": Appearance,
    "height_overlap": HeightOverlap,
}
_PREFERENCES: dict[str, type] = {
    "direction": Direction,
    "confidence": Confidence,
    "shape": Shape,
    "mahalanobis": Mahalanobis,
    "appearance_floor": AppearanceFloor,
    "appearance_bonus": AppearanceBonus,
}
_LATER: tuple[str, ...] = ()


def _fields(cls: type) -> list[str]:
    return [f.name for f in dataclasses.fields(cls)]


def to_dict(config: Config) -> dict[str, Any]:
    """See `Config.to_dict`."""
    if uses_custom(config):
        raise ConfigError("Config with Custom(...) cannot be saved to dict/TOML/JSON")
    overrides = cast(tuple[tuple[int, ClassOverride], ...], config.per_class)
    return {
        "schema": SCHEMA,
        "same_class": config.same_class,
        "geometry": config.geometry,
        "per_class": {
            str(class_id): {
                field: value
                for field in _fields(ClassOverride)
                if (value := getattr(override, field)) is not None
            }
            for class_id, override in overrides
        },
        "class_groups": [list(group) for group in config.class_groups],
        "scores": dataclasses.asdict(config.scores),
        "motion": _typed_dict(config.motion, _MOTIONS),
        "lifecycle": dataclasses.asdict(config.lifecycle),
        "appearance": dataclasses.asdict(config.appearance),
        "stages": [
            {
                "dets": stage.dets,
                "tracks": list(stage.tracks),
                "similarity": _similarity_to_list(stage.similarity),
                "min_similarity": stage.min_similarity,
                "min_similarity_per_tenfold": stage.min_similarity_per_tenfold,
                "prefer": [_typed_dict(p, _PREFERENCES) for p in stage.prefer],
            }
            for stage in config.stages
        ],
    }


def _similarity_to_list(similarity: Similarity) -> list[dict[str, Any]]:
    terms = similarity.terms if isinstance(similarity, Product) else (similarity,)
    return [_typed_dict(term, _TERMS) for term in terms]


def _typed_dict(block: Any, kinds: Mapping[str, type]) -> dict[str, Any]:  # noqa: ANN401
    kind = next(name for name, cls in kinds.items() if isinstance(block, cls))
    return {"type": kind, **dataclasses.asdict(block)}


def _table(data: object, path: str, names: list[str]) -> Mapping[str, Any]:
    """Check that ``data`` is a table with exactly the keys ``names``."""
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path or 'the config'} must be a table, got {data!r}")
    prefix = f"{path}." if path else ""
    for key in data:
        if key not in names:
            later = " (it comes in v0.2)" if key in _LATER else ""
            raise ConfigError(
                f"{prefix}{key} is not a known field{later}. Allowed: {', '.join(names)}"
            )
    for name in names:
        if name not in data:
            raise ConfigError(f"{prefix}{name} is missing")
        if data[name] is None:
            raise ConfigError(f"{prefix}{name} must not be null")
    return data


def _build(cls: type[_Built], path: str, values: Mapping[str, Any]) -> _Built:
    """``cls(**values)``, with the class name in any error replaced by ``path``."""
    try:
        return cls(**values)
    except ConfigError as error:
        message = str(error).replace(f"{cls.__name__}.", f"{path}.", 1)
        raise ConfigError(message) from None


def _array(data: object, path: str) -> list[Any]:
    if not isinstance(data, list | tuple):
        raise ConfigError(f"{path} must be a list, got {data!r}")
    return list(data)


def _typed(data: object, path: str, kinds: Mapping[str, type]) -> Any:  # noqa: ANN401
    # The type decides which other keys are allowed, so it is read first.
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path} must be a table, got {data!r}")
    if "type" not in data:
        raise ConfigError(f"{path}.type is missing")
    kind = data["type"]
    cls = kinds.get(kind) if isinstance(kind, str) else None
    if cls is None:
        *others, last = map(repr, kinds)
        allowed = f"{', '.join(others)} or {last}" if others else last
        raise ConfigError(f"{path}.type must be {allowed}, got {kind!r}")
    values = dict(_table(data, path, ["type", *_fields(cls)]))
    del values["type"]
    return _build(cls, path, values)


def _stage(data: object, path: str) -> Match:
    values = dict(_table(data, path, _fields(Match)))
    terms = [
        _typed(term, f"{path}.similarity[{i}]", _TERMS)
        for i, term in enumerate(_array(values["similarity"], f"{path}.similarity"))
    ]
    if not terms:
        raise ConfigError(f"{path}.similarity needs exactly one IoU, BBSI or Appearance, got []")
    values["similarity"] = terms[0] if len(terms) == 1 else Product(tuple(terms))
    values["prefer"] = [
        _typed(preference, f"{path}.prefer[{i}]", _PREFERENCES)
        for i, preference in enumerate(_array(values["prefer"], f"{path}.prefer"))
    ]
    return _build(Match, path, values)


def _per_class(data: object) -> dict[int, ClassOverride]:
    if not isinstance(data, Mapping):
        raise ConfigError(f"per_class must be a table, got {data!r}")
    allowed = ", ".join(_fields(ClassOverride))
    entries: dict[int, ClassOverride] = {}
    for key, value in data.items():
        if not isinstance(key, str):
            raise ConfigError(f"per_class keys must be strings of whole numbers, got {key!r}")
        try:
            class_id = int(key)
        except ValueError:
            raise ConfigError(f"per_class key {key!r} must be a whole class ID") from None
        if str(class_id) != key:
            raise ConfigError(f"per_class key {key!r} must be written as {str(class_id)!r}")
        if not -16_777_216 <= class_id <= 16_777_216:
            raise ConfigError(
                f"per_class class ID must be between -16777216 and 16777216, got {class_id}"
            )
        path = f"per_class[{key}]"
        if not isinstance(value, Mapping):
            raise ConfigError(f"{path} must be a table, got {value!r}")
        fields: dict[str, Any] = {}
        for name, field_value in value.items():
            if name not in _fields(ClassOverride):
                raise ConfigError(f"{path}.{name} is not a known field. Allowed: {allowed}")
            if field_value is None:
                raise ConfigError(f"{path}.{name} must not be null")
            fields[name] = field_value
        if not fields:
            raise ConfigError(f"{path} must not be empty: set at least one override field")
        entries[class_id] = _build(ClassOverride, path, fields)
    return dict(sorted(entries.items()))


def _class_groups(data: object) -> list[list[Any]]:
    return [
        _array(group, f"class_groups[{i}]") for i, group in enumerate(_array(data, "class_groups"))
    ]


def _with_defaults(table: object, defaults: tuple[tuple[str, Any], ...]) -> object:
    """A copy of the mapping ``table`` with each missing key of ``defaults`` filled in."""
    if not isinstance(table, Mapping):
        return table
    filled = dict(table)
    for name, default in defaults:
        filled.setdefault(name, default)
    return filled


def _migrate(data: dict[str, Any], schema: int) -> dict[str, Any]:
    """Fill in the fields that older schemas did not have."""
    if schema <= 3:
        data["appearance"] = _with_defaults(data.get("appearance"), (("refresh_s", 1.0),))
        if schema <= 2:
            if schema == 1:
                data.setdefault("per_class", {})
                data.setdefault("class_groups", [])
            data.setdefault("geometry", "axis_aligned")
    if schema <= 4:
        # Schema 4 was written before border re-entry and score-scaled noise; older
        # files without the new keys load with their defaults.
        data["lifecycle"] = _with_defaults(
            data.get("lifecycle"),
            (
                ("reentry_unseen_s", 0.0),
                ("reentry_margin", 0.0),
                ("reentry_min_pan", 0.35),
                ("reentry_pan_tau_s", 3.0),
            ),
        )
        motion = data.get("motion")
        if isinstance(motion, Mapping) and motion.get("type") == "constant_velocity":
            data["motion"] = _with_defaults(
                motion,
                (
                    ("noise_by_score", False),
                    ("noise_score_scale", 2.5),
                    ("noise_score_floor", 0.25),
                    ("freeze_lost_size", False),
                ),
            )
    return data


def from_dict(data: Mapping[str, Any]) -> Config:
    """See `Config.from_dict`."""
    if not isinstance(data, Mapping):
        raise ConfigError(f"the config must be a table, got {data!r}")
    # The schema comes first: a newer file may well have fields unknown here.
    if "schema" not in data:
        raise ConfigError("schema is missing")
    schema = data["schema"]
    if isinstance(schema, bool) or not isinstance(schema, int) or schema < 1:
        raise ConfigError(f"schema must be {SCHEMA}, got {schema!r}")
    if schema > SCHEMA:
        raise ConfigError(
            f"schema {schema} is newer than this version of tracky reads ({SCHEMA}). Upgrade tracky"
        )
    data = _migrate(dict(data), schema)
    values = dict(_table(data, "", ["schema", *_fields(Config)]))
    del values["schema"]
    for name, cls in _PLAIN_TABLES.items():
        values[name] = _build(cls, name, _table(values[name], name, _fields(cls)))
    values["motion"] = _typed(values["motion"], "motion", _MOTIONS)
    values["per_class"] = _per_class(values["per_class"])
    values["class_groups"] = _class_groups(values["class_groups"])
    values["stages"] = [
        _stage(stage, f"stages[{i}]") for i, stage in enumerate(_array(values["stages"], "stages"))
    ]
    try:
        return Config(**values)
    except ConfigError as error:
        raise ConfigError(str(error).removeprefix("Config.")) from None


def _toml_string(value: str) -> str:
    # JSON string escapes are valid in TOML. TOML also wants DEL escaped.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def _toml_key(key: str) -> str:
    if (
        key
        and (key[0].isascii() and (key[0].isalpha() or key[0] == "_"))
        and all(c.isascii() and (c.isalnum() or c in "_-") for c in key)
    ):
        return key
    return _toml_string(key)


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        # repr is the shortest text that reads back as the same float, and every
        # form it gives for a finite number is valid TOML.
        return repr(value)
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, list):
        return f"[{', '.join(map(_toml_value, value))}]"
    assert isinstance(value, dict)
    return (
        "{" + ", ".join(f"{_toml_key(str(k))} = {_toml_value(v)}" for k, v in value.items()) + "}"
    )


def to_toml(data: Mapping[str, Any]) -> str:
    """Write what `to_dict` returns as TOML. Keys are field names, so they need no quotes."""
    top = [f"{k} = {_toml_value(v)}" for k, v in data.items() if k not in (*_TABLES, "stages")]
    sections = [("[" + name + "]", data[name]) for name in _TABLES]
    sections += [("[[stages]]", stage) for stage in data["stages"]]
    lines = top
    for header, table in sections:
        lines += ["", header, *(f"{k} = {_toml_value(v)}" for k, v in table.items())]
    return "\n".join(lines) + "\n"


def _suffix(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in (".toml", ".json"):
        raise ConfigError(f"a config file must end in .toml or .json, got {str(path)!r}")
    return suffix


def save(config: Config, path: str | os.PathLike[str]) -> None:
    """See `Config.save`."""
    target = Path(path)
    data = to_dict(config)
    if _suffix(target) == ".toml":
        text = to_toml(data)
    else:
        text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    target.write_text(text, encoding="utf-8")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    table = dict(pairs)
    if len(table) != len(pairs):
        keys = [key for key, _ in pairs]
        raise ConfigError(f"duplicate key {max(keys, key=keys.count)!r}")
    return table


def load(path: str | os.PathLike[str]) -> Config:
    """See `Config.load`."""
    source = Path(path)
    suffix = _suffix(source)
    try:
        text = source.read_text(encoding="utf-8")
        if suffix == ".toml":
            import tomllib  # noqa: PLC0415 (keeps `import tracky` quick)

            data = tomllib.loads(text)
        else:
            data = json.loads(text, object_pairs_hook=_unique_keys)
    except ConfigError:
        raise
    except ValueError as error:  # bad TOML, JSON or UTF-8
        raise ConfigError(f"cannot read {str(source)!r}: {error}") from None
    return from_dict(data)
