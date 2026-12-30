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
from typing import Any, TypeVar

from tracky.config import (
    BBSI,
    Appearance,
    AppearanceBonus,
    AppearanceFloor,
    AppearanceMemory,
    AverageVelocity,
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
)

SCHEMA = 1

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
_LATER = ("per_class", "class_groups")


def _fields(cls: type) -> list[str]:
    return [f.name for f in dataclasses.fields(cls)]


def to_dict(config: Config) -> dict[str, Any]:
    """See `Config.to_dict`."""
    return {
        "schema": SCHEMA,
        "same_class": config.same_class,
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
    values = dict(_table(data, "", ["schema", *_fields(Config)]))
    del values["schema"]
    for name, cls in _PLAIN_TABLES.items():
        values[name] = _build(cls, name, _table(values[name], name, _fields(cls)))
    values["motion"] = _typed(values["motion"], "motion", _MOTIONS)
    values["stages"] = [
        _stage(stage, f"stages[{i}]") for i, stage in enumerate(_array(values["stages"], "stages"))
    ]
    try:
        return Config(**values)
    except ConfigError as error:
        raise ConfigError(str(error).removeprefix("Config.")) from None


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        # repr is the shortest text that reads back as the same float, and every
        # form it gives for a finite number is valid TOML.
        return repr(value)
    if isinstance(value, str):
        # JSON string escapes are valid in TOML. TOML also wants DEL escaped.
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, list):
        return f"[{', '.join(map(_toml_value, value))}]"
    assert isinstance(value, dict)
    return "{" + ", ".join(f"{k} = {_toml_value(v)}" for k, v in value.items()) + "}"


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
