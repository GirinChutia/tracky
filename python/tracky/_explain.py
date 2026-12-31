"""The text behind `Tracker.explain`."""

from collections.abc import Mapping
from typing import cast

from tracky.config import AppearanceMemory, ClassOverride, Config, Match, uses_appearance
from tracky.presets import PRESETS

# Settings that add something only when they are not this value.
_OFF: dict[str, object] = {
    "strong_per_tenfold": 0.0,
    "new_track_per_tenfold": 0.0,
    "min_similarity_per_tenfold": 0.0,
    "prefer": (),
    "replay_gaps": False,
    "noise_by_score": False,
    "freeze_lost_size": False,
    "edge_margin": 0.0,
    "fade_s": 0.0,
    "reentry_unseen_s": 0.0,
    "new_track_max_iou": 1.0,
    "class_groups": (),
}


def _text(value: object) -> str:
    if isinstance(value, tuple):
        return ", ".join(v if isinstance(v, str) else repr(v) for v in value) or "none"
    return value if isinstance(value, str) else repr(value)


def _stage(stage: Match) -> dict[str, object]:
    return {
        "dets": stage.dets,
        "tracks": tuple(stage.tracks),
        "similarity": stage.similarity,
        "min_similarity": stage.min_similarity,
        "min_similarity_per_tenfold": stage.min_similarity_per_tenfold,
        "prefer": tuple(stage.prefer),
    }


def _sections(config: Config) -> dict[str, dict[str, object]]:
    scores, motion, lifecycle = config.scores, config.motion, config.lifecycle
    sections: dict[str, dict[str, object]] = {
        name: {field: getattr(part, field) for field in part.__dataclass_fields__}
        for name, part in (("scores", scores), ("motion", motion), ("lifecycle", lifecycle))
    }
    sections["motion"] = {"type": type(motion).__name__, **sections["motion"]}
    sections["classes"] = {
        "same_class": config.same_class,
        "class_groups": config.class_groups,
        "geometry": config.geometry,
    }
    for i, stage in enumerate(config.stages):
        sections[f"stages[{i}]"] = _stage(stage)
    # Only a config whose stages read the memory has an appearance section.
    if uses_appearance(config):
        sections["appearance"] = {
            field: getattr(config.appearance, field)
            for field in AppearanceMemory.__dataclass_fields__
        }
    overrides = cast(tuple[tuple[int, ClassOverride], ...], config.per_class)
    for class_id, override in overrides:
        sections[f"per_class[{class_id}]"] = {
            field: getattr(override, field)
            for field in ClassOverride.__dataclass_fields__
            if getattr(override, field) is not None
        }
    return sections


def _override_global(config: Config, field: str) -> object:
    if field == "strong_score":
        return config.scores.strong
    if field == "weak_score":
        return config.scores.weak
    if field == "new_track_score":
        return config.scores.new_track
    return getattr(config.lifecycle, field)


def explain(config: Config, preset: str | None, options: Mapping[str, str]) -> str:
    """Render ``config`` and the tracker ``options``.

    With a preset name, each value that differs from the preset's own is marked.
    """
    sections = _sections(config)
    base = None if preset is None else _sections(PRESETS[preset]())
    lines = [f"preset {preset}" if preset else "custom config"]
    for section, values in sections.items():
        lines += ["", section]
        theirs = None if base is None else base.get(section)
        for name, value in values.items():
            override = section.startswith("per_class[")
            if not override and _is_off(name, values) and (theirs is None or _is_off(name, theirs)):
                continue
            mark = ""
            if override:
                mark = f"(class override; global {_text(_override_global(config, name))})"
            elif base is not None:
                if theirs is None:
                    mark = f"(you; {preset} has no {section})"
                # Another motion type has other fields; its "type" line carries the mark.
                elif name in theirs and theirs[name] != value:
                    mark = f"(you; {preset} uses {_text(theirs[name])})"
            lines.append(_line(name, _text(value), mark))
    for section in base or {}:
        if section not in sections:
            lines += ["", f"{section}: none (you; {preset} has one)"]
    lines += ["", "input and output"]
    lines += [_line(name, value, "") for name, value in options.items()]
    return "\n".join(lines)


def _is_off(name: str, values: Mapping[str, object]) -> bool:
    # The time near the edge means nothing without a margin, and the floor of a fade
    # nothing without a fade time.
    if name == "edge_unseen_s":
        name = "edge_margin"
    if name == "fade_to":
        name = "fade_s"
    if name in ("noise_score_scale", "noise_score_floor"):
        return not values.get("noise_by_score", False)
    if name in ("reentry_margin", "reentry_min_pan", "reentry_pan_tau_s"):
        return values.get("reentry_unseen_s", 0.0) == 0.0
    return name in _OFF and values.get(name, _OFF[name]) == _OFF[name]


def _line(name: str, value: str, mark: str) -> str:
    # At least one space after a long name, and before a mark after a long value.
    return f"  {name:<21} {value:<6} {mark}".rstrip()
