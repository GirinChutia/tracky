"""The text behind `Tracker.explain`."""

from collections.abc import Mapping

from tracky.config import Config, Match
from tracky.presets import PRESETS


def _text(value: object) -> str:
    if isinstance(value, tuple):
        return ", ".join(value)
    return value if isinstance(value, str) else repr(value)


def _stage(stage: Match) -> dict[str, object]:
    return {
        "dets": stage.dets,
        "tracks": tuple(stage.tracks),
        "similarity": stage.similarity,
        "min_similarity": stage.min_similarity,
    }


def _sections(config: Config) -> dict[str, dict[str, object]]:
    scores, motion, lifecycle = config.scores, config.motion, config.lifecycle
    sections: dict[str, dict[str, object]] = {
        name: {field: getattr(part, field) for field in part.__dataclass_fields__}
        for name, part in (("scores", scores), ("motion", motion), ("lifecycle", lifecycle))
    }
    sections["classes"] = {"same_class": config.same_class}
    for i, stage in enumerate(config.stages):
        sections[f"stages[{i}]"] = _stage(stage)
    return sections


def explain(config: Config, preset: str | None, options: Mapping[str, str]) -> str:
    """Render ``config`` and the tracker ``options``.

    With a preset name, each value that differs from the preset's own is marked.
    """
    sections = _sections(config)
    base = None if preset is None else _sections(PRESETS[preset]())
    lines = [f"preset {preset}" if preset else "custom config"]
    for section, values in sections.items():
        lines += ["", section]
        for name, value in values.items():
            mark = ""
            if base is not None:
                if section not in base:
                    mark = f"(you; {preset} has no {section})"
                elif base[section][name] != value:
                    mark = f"(you; {preset} uses {_text(base[section][name])})"
            lines.append(_line(name, _text(value), mark))
    for section in base or {}:
        if section not in sections:
            lines += ["", f"{section}: none (you; {preset} has one)"]
    lines += ["", "input and output"]
    lines += [_line(name, value, "") for name, value in options.items()]
    return "\n".join(lines)


def _line(name: str, value: str, mark: str) -> str:
    # At least one space before a mark, even after a long value.
    return f"  {name:<22}{value:<6} {mark}".rstrip()
