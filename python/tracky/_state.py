"""The saved tracker-state container and its strict JSON metadata.

The container is little-endian with no padding: magic, format version, the UTF-8
JSON metadata, the native state bytes and a CRC-32 over metadata plus state.
"""

from __future__ import annotations

import json
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Never, cast

import numpy as np

from tracky.config import Config, ConfigError, _number, _sequence
from tracky.presets import PRESETS

MAGIC = b"TRKYSTAT"
FORMAT_VERSION = 1

_HEADER = struct.Struct("<8sII")
_U32 = struct.Struct("<I")

Invalid = Literal["raise", "drop"]
OnBadTime = Literal["raise", "skip"]

__all__ = [
    "FORMAT_VERSION",
    "MAGIC",
    "StateMetadata",
    "decode",
    "decode_metadata",
    "encode",
    "encode_metadata",
]


@dataclass(frozen=True, slots=True)
class StateMetadata:
    """The validated metadata of a saved tracker state."""

    config: Config
    fps: float | None
    invalid: Invalid
    on_bad_time: OnBadTime
    include: tuple[str, ...]
    image_size: tuple[float, float] | None
    preset: str | None
    preset_options: dict[str, Any] | None


def encode(meta: bytes, state: bytes) -> bytes:
    """Wrap metadata and native state bytes in the state container."""
    if len(meta) > 0xFFFF_FFFF or len(state) > 0xFFFF_FFFF:
        raise ValueError("saved state is too large")
    crc = zlib.crc32(state, zlib.crc32(meta)) & 0xFFFF_FFFF
    return (
        _HEADER.pack(MAGIC, FORMAT_VERSION, len(meta))
        + meta
        + _U32.pack(len(state))
        + state
        + _U32.pack(crc)
    )


def decode(data: bytes | bytearray | memoryview) -> tuple[bytes, bytes]:
    """Read and check the state container, returning ``(meta, state)``."""
    if not isinstance(data, bytes | bytearray | memoryview):
        raise TypeError(f"state must be bytes, bytearray or memoryview, got {type(data).__name__}")
    raw = bytes(data)
    minimum = _HEADER.size + _U32.size + _U32.size
    if len(raw) < minimum:
        raise ValueError("saved state is truncated")
    magic, version, meta_len = _HEADER.unpack_from(raw, 0)
    if magic != MAGIC:
        raise ValueError(f"saved state has bad magic {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(
            f"unsupported saved state format version {version}; this version reads {FORMAT_VERSION}"
        )
    offset = _HEADER.size
    meta_end = offset + meta_len
    limit = len(raw) - _U32.size
    if meta_end + _U32.size > limit:
        raise ValueError("saved state is truncated")
    meta = raw[offset:meta_end]
    offset = meta_end
    (state_len,) = _U32.unpack_from(raw, offset)
    offset += _U32.size
    state_end = offset + state_len
    if state_end > limit:
        raise ValueError("saved state is truncated")
    if state_end != limit:
        raise ValueError(f"saved state has {limit - state_end} trailing bytes")
    state = raw[offset:state_end]
    (expected_crc,) = _U32.unpack_from(raw, limit)
    actual_crc = zlib.crc32(state, zlib.crc32(meta)) & 0xFFFF_FFFF
    if actual_crc != expected_crc:
        raise ValueError(
            f"saved state CRC-32 mismatch: expected {expected_crc:08x}, got {actual_crc:08x}"
        )
    return meta, state


def _json_default(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{value!r} is not JSON serializable")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    table = dict(pairs)
    if len(table) != len(pairs):
        keys = [key for key, _ in pairs]
        raise ConfigError(f"duplicate key {max(keys, key=keys.count)!r} in state metadata")
    return table


def _reject_constant(token: str) -> Never:
    raise ConfigError(f"{token} is not allowed in state metadata JSON")


def _table(data: object, path: str, keys: Sequence[str]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must be a JSON object, got {data!r}")
    for key in data:
        if key not in keys:
            raise ConfigError(f"{path}.{key} is not a known field. Allowed: {', '.join(keys)}")
    for key in keys:
        if key not in data:
            raise ConfigError(f"{path}.{key} is missing")
    return cast("dict[str, Any]", data)


def encode_metadata(
    config: Config,
    *,
    fps: float | None,
    invalid: str,
    on_bad_time: str,
    include: Sequence[str],
    image_size: tuple[float, float] | None,
    preset: str | None,
    preset_options: Mapping[str, Any] | None,
) -> bytes:
    """Encode the tracker's config and options as strict JSON bytes."""
    options = {
        "fps": fps,
        "invalid": invalid,
        "on_bad_time": on_bad_time,
        "include": list(include),
        "image_size": None if image_size is None else list(image_size),
    }
    meta = {
        "config": config.to_dict(),
        "options": options,
        "preset": preset,
        "preset_options": None if preset_options is None else dict(preset_options),
    }
    try:
        text = json.dumps(
            meta,
            allow_nan=False,
            separators=(",", ":"),
            ensure_ascii=False,
            default=_json_default,
        )
    except (TypeError, ValueError) as error:
        raise ConfigError(f"cannot encode state metadata: {error}") from None
    return text.encode("utf-8")


def _options(  # noqa: PLR0912
    data: object,
) -> tuple[float | None, Invalid, OnBadTime, tuple[str, ...], tuple[float, float] | None]:
    values = _table(
        data,
        "metadata.options",
        ("fps", "invalid", "on_bad_time", "include", "image_size"),
    )
    raw_fps = values["fps"]
    if raw_fps is None:
        fps = None
    else:
        fps = _number("fps", raw_fps, 0.0)
        if fps == 0:
            raise ConfigError("fps must be above 0, got 0")
    raw_invalid = values["invalid"]
    if not isinstance(raw_invalid, str) or raw_invalid not in ("raise", "drop"):
        raise ConfigError(f"invalid must be 'raise' or 'drop', got {raw_invalid!r}")
    invalid = cast("Invalid", raw_invalid)
    raw_bad_time = values["on_bad_time"]
    if not isinstance(raw_bad_time, str) or raw_bad_time not in ("raise", "skip"):
        raise ConfigError(f"on_bad_time must be 'raise' or 'skip', got {raw_bad_time!r}")
    on_bad_time = cast("OnBadTime", raw_bad_time)
    raw_include = values["include"]
    if not isinstance(raw_include, list):
        raise ConfigError(
            "include must hold only 'tentative' and 'lost' (confirmed tracks are always "
            f"returned), got {raw_include!r}"
        )
    states: list[str] = []
    for state in raw_include:
        if not isinstance(state, str) or state not in ("tentative", "lost"):
            raise ConfigError(
                "include must hold only 'tentative' and 'lost' (confirmed tracks are always "
                f"returned), got {raw_include!r}"
            )
        if state in states:
            raise ConfigError(f"include holds {state!r} more than once, got {raw_include!r}")
        states.append(state)
    include = tuple(state for state in ("tentative", "lost") if state in states)
    raw_size = values["image_size"]
    if raw_size is None:
        image_size = None
    else:
        sizes = _sequence("image_size", raw_size)
        if len(sizes) != 2:
            raise ConfigError(f"image_size must be (width, height), got {raw_size!r}")
        width, height = (_number("image_size", size, 0.0) for size in sizes)
        if not width or not height:
            raise ConfigError(f"image_size must be above 0, got {raw_size!r}")
        image_size = (width, height)
    return fps, invalid, on_bad_time, include, image_size


def _preset(data: object, options: object) -> tuple[str | None, dict[str, Any] | None]:
    if data is None:
        if options is not None:
            raise ConfigError("preset_options must be null when preset is null")
        return None, None
    if not isinstance(data, str):
        raise ConfigError(f"preset must be a string or null, got {data!r}")
    if data not in PRESETS:
        raise ConfigError(f"unknown preset {data!r} in state metadata")
    if not isinstance(options, dict):
        raise ConfigError(f"preset_options must be a JSON object or null, got {options!r}")
    allowed = PRESETS[data].__kwdefaults__ or {}
    result: dict[str, Any] = {}
    for key, value in options.items():
        if not isinstance(key, str) or key not in allowed:
            raise ConfigError(
                f"unknown option {key!r} for preset {data!r}. Allowed: {', '.join(allowed)}"
            )
        default = allowed[key]
        stored = tuple(value) if isinstance(default, tuple) and isinstance(value, list) else value
        result[key] = stored
    PRESETS[data](**result)
    return data, result


def decode_metadata(meta: bytes) -> StateMetadata:
    """Parse and validate the strict JSON metadata of a saved state."""
    try:
        text = meta.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ConfigError(f"state metadata is not UTF-8: {error}") from None
    try:
        data = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except ConfigError:
        raise
    except ValueError as error:
        raise ConfigError(f"cannot read state metadata JSON: {error}") from None
    table = _table(data, "state metadata", ("config", "options", "preset", "preset_options"))
    config = Config.from_dict(table["config"])
    fps, invalid, on_bad_time, include, image_size = _options(table["options"])
    preset, preset_options = _preset(table["preset"], table["preset_options"])
    return StateMetadata(
        config=config,
        fps=fps,
        invalid=invalid,
        on_bad_time=on_bad_time,
        include=include,
        image_size=image_size,
        preset=preset,
        preset_options=preset_options,
    )
