r"""Draw the README figure as light and dark SVGs from the published results file.

Usage::

    python -m benchmarks.render_figures docs/benchmarks/results.json --out-dir docs/assets

``accuracy-latency-*.svg`` plots HOTA against the median time per frame of tracky's
default preset and every other package.
Only the standard library is needed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
PRESET = "tracky-tracky"
WIDTH = 840
Y_STEP = 5.0

# The package colors stay distinguishable with the common kinds of color blindness, and each
# package also has its own shape.
THEMES: dict[str, dict[str, str]] = {
    "light": {
        "surface": "#ffffff",
        "ink": "#1f2328",
        "muted": "#59636e",
        "grid": "#e4e8ec",
        "accent": "#0d9488",
        "boxmot": "#c2410c",
        "trackers": "#2563eb",
        "supervision": "#a21caf",
    },
    "dark": {
        "surface": "#0d1117",
        "ink": "#f0f6fc",
        "muted": "#9198a1",
        "grid": "#262c34",
        "accent": "#14a89a",
        "boxmot": "#e07a2f",
        "trackers": "#4f7df0",
        "supervision": "#b83280",
    },
}

LABELS: dict[str, str] = {
    "boxmot-occluboost": "BoxMOT OccluBoost",
    "boxmot-hybridsort": "BoxMOT HybridSORT",
    "boxmot-sfsort": "BoxMOT SFSORT",
    "boxmot-botsort": "BoxMOT BoT-SORT",
    "boxmot-bytetrack": "BoxMOT ByteTrack",
    "boxmot-ocsort": "BoxMOT OC-SORT",
    "boxmot-boosttrack": "BoxMOT BoostTrack",
    "boxmot-deepocsort": "BoxMOT Deep OC-SORT",
    "trackers-botsort": "Roboflow BoT-SORT",
    "trackers-bytetrack": "Roboflow ByteTrack",
    "trackers-cbiou": "Roboflow C-BIoU",
    "trackers-ocsort": "Roboflow OC-SORT",
    "trackers-sort": "Roboflow SORT",
    "supervision-bytetrack": "supervision ByteTrack",
}

SHAPES = {"boxmot": "circle", "trackers": "square", "supervision": "triangle"}


def text(
    x: float,
    y: float,
    content: str,
    fill: str,
    size: float = 12,
    *,
    anchor: str = "start",
    weight: int = 400,
    extra: str = "",
) -> str:
    """One SVG text element."""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size:g}" '
        f'font-weight="{weight}" text-anchor="{anchor}" fill="{fill}"{extra}>{content}</text>'
    )


def line(x1: float, y1: float, x2: float, y2: float, stroke: str, *, width: float = 1) -> str:
    """One SVG line element."""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{width:g}"/>'
    )


def mark(
    package: str,
    x: float,
    y: float,
    theme: Mapping[str, str],
    *,
    strong: bool = True,
) -> str:
    """One data point, with a ring in the surface color so that overlaps stay legible."""
    surface = f'stroke="{theme["surface"]}" stroke-width="1.5"'
    r = 4.4
    if package == "tracky":
        r = 8.5
        points = f"{x:.1f},{y - r:.1f} {x + r:.1f},{y:.1f} {x:.1f},{y + r:.1f} {x - r:.1f},{y:.1f}"
        return f'<polygon points="{points}" fill="{theme["accent"]}" {surface}/>'
    shape = SHAPES[package]
    opacity = "" if strong else ' fill-opacity="0.5"'
    fill = f'fill="{theme[package]}"{opacity} {surface}'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 0.4:.1f}" {fill}/>'
    if shape == "square":
        side = 2 * r
        return (
            f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{side:.1f}" height="{side:.1f}" {fill}/>'
        )
    if shape == "triangle":
        r = 5.4
        points = f"{x:.1f},{y - r:.1f} {x + r:.1f},{y + r * 0.8:.1f} {x - r:.1f},{y + r * 0.8:.1f}"
        return f'<polygon points="{points}" {fill}/>'
    raise ValueError(f"unknown shape {shape!r}")


def frontier(trackers: Mapping[str, Mapping[str, Any]]) -> list[tuple[float, float]]:
    """The trackers that no other tracker beats on both time and HOTA, fastest first."""
    found: list[tuple[float, float]] = []
    points = [(float(t["median_us"]), float(t["HOTA"])) for t in trackers.values()]
    # Of trackers with the same time, the most accurate comes first and beats the others.
    for time_us, hota in sorted(points, key=lambda point: (point[0], -point[1])):
        if not found or hota > found[-1][1]:
            found.append((time_us, hota))
    return found


def heading(title: str, reading: str, theme: Mapping[str, str]) -> list[str]:
    """A title, and a line that says how to read the figure."""
    return [
        text(16, 28, title, theme["ink"], 16, weight=700),
        text(16, 49, reading, theme["muted"], 12.5),
    ]


def svg(height: float, label: str, theme: Mapping[str, str], parts: Sequence[str]) -> str:
    """The complete SVG document."""
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height:g}" '
        f'width="{WIDTH}" height="{height:g}" role="img" aria-label="{label}">'
    )
    background = f'<rect width="{WIDTH}" height="{height:g}" rx="8" fill="{theme["surface"]}"/>'
    return "\n".join([head, background, *parts, "</svg>"]) + "\n"


def _panel(
    data: Mapping[str, Any], theme: Mapping[str, str], box: tuple[float, float, float, float]
) -> list[str]:
    x0, y0, x1, y1 = box
    ours = data["trackers"][PRESET]
    trackers = {k: v for k, v in data["trackers"].items() if not k.startswith("tracky-")}
    scores = [float(t["HOTA"]) for t in (ours, *trackers.values())]
    top = Y_STEP * math.ceil((max(scores) + 1.0) / Y_STEP)
    bottom = min(top - 20.0, Y_STEP * math.floor(min(scores) / Y_STEP))
    low, high = 0.0, 4.3  # powers of ten, in microseconds

    def px(time_us: float) -> float:
        """Faster is further right."""
        return x1 - (math.log10(time_us) - low) / (high - low) * (x1 - x0)

    def py(hota: float) -> float:
        return y1 - (hota - bottom) / (top - bottom) * (y1 - y0)

    count = len(data["sequences"])
    title = (
        f'{data["name"]}<tspan font-weight="400" fill="{theme["muted"]}">'
        f"  {data['split']}, {count} videos</tspan>"
    )
    parts = [text(x0, y0 - 12, title, theme["ink"], 14, weight=700)]
    value = bottom
    while value <= top + 1e-9:
        parts.append(line(x0, py(value), x1, py(value), theme["grid"]))
        parts.append(text(x0 - 8, py(value) + 4, f"{value:g}", theme["muted"], 11.5, anchor="end"))
        value += Y_STEP
    parts.append(line(x0, y1, x1, y1, theme["muted"]))
    for exponent, label in enumerate(("1 µs", "10 µs", "100 µs", "1 ms", "10 ms")):
        x = px(10.0**exponent)
        parts.append(line(x, y1, x, y1 + 5, theme["muted"]))
        parts.append(text(x, y1 + 19, label, theme["muted"], 11.5, anchor="middle"))

    parts.append(text(x0, y1 + 40, "\u2190 slower", theme["ink"], 12, weight=600))
    parts.append(text(x1, y1 + 40, "faster \u2192", theme["ink"], 12, anchor="end", weight=600))
    caption = "Time per video frame"
    parts.append(text((x0 + x1) / 2, y1 + 40, caption, theme["muted"], 12, anchor="middle"))

    steps = frontier(trackers)
    path = f"M{px(steps[0][0]):.1f},{py(steps[0][1]):.1f}"
    for time_us, hota in steps[1:]:
        path += f" H{px(time_us):.1f} V{py(hota):.1f}"
    parts.append(f'<path d="{path}" fill="none" stroke="{theme["muted"]}" stroke-width="1.8"/>')
    beaten = [
        (name, row, (float(row["median_us"]), float(row["HOTA"])) not in steps)
        for name, row in trackers.items()
    ]
    for name, row, faint in sorted(beaten, key=lambda item: not item[2]):
        package = name.split("-", 1)[0]
        parts.append(mark(package, px(row["median_us"]), py(row["HOTA"]), theme, strong=not faint))
    x, y = px(ours["median_us"]), py(ours["HOTA"])
    parts.append(mark("tracky", x, y, theme))
    score = f"tracky {ours['HOTA']:.2f}"
    parts.append(
        text(min(x, x1 - 36), y - 15, score, theme["ink"], 12.5, anchor="middle", weight=700)
    )

    best, fastest = data["best_other"], data["fastest_other"]
    row = trackers[best]
    x, y = px(row["median_us"]), py(row["HOTA"])
    label = f'{LABELS[best]} <tspan font-weight="700">{row["HOTA"]:.2f}</tspan>'
    parts.append(text(max(x, x0 + 78), y - 12, label, theme["ink"], 11.5, anchor="middle"))
    if fastest != best:
        row = trackers[fastest]
        x, y = px(row["median_us"]), py(row["HOTA"])
        parts.append(text(x + 9, y + 4, LABELS[fastest], theme["muted"], 11.5))
    return parts


def accuracy_latency(results: Mapping[str, Any], theme: Mapping[str, str]) -> str:
    """HOTA against median time per frame, one panel per dataset."""
    parts = heading(
        "Accuracy and speed of 15 trackers",
        "Best is top right: fast and accurate. Each step to the right is 10 times faster. "
        "Faded: not on the line.",
        theme,
    )
    legend = (
        ("tracky", "tracky", 16.0),
        ("boxmot", "BoxMOT", 92.0),
        ("trackers", "Roboflow trackers", 172.0),
        ("supervision", "supervision", 312.0),
    )
    for package, label, x in legend:
        parts.append(mark(package, x + 4, 78, theme))
        weight = 600 if package == "tracky" else 400
        parts.append(text(x + 17, 82.2, label, theme["ink"], 12, weight=weight))
    parts.append(line(422, 78, 446, 78, theme["muted"], width=1.8))
    parts.append(text(454, 82.2, "best of the other packages at each speed", theme["ink"], 12))
    columns = ((48.0, 408.0), (466.0, 826.0))
    rows = ((134.0, 330.0), (418.0, 614.0))
    for index, data in enumerate(results["datasets"].values()):
        (x0, x1), (y0, y1) = columns[index % 2], rows[index // 2]
        parts += _panel(data, theme, (x0, y0, x1, y1))
        if index % 2 == 0:
            middle = (y0 + y1) / 2
            turn = f' transform="rotate(-90 13 {middle:.1f})"'
            muted = theme["muted"]
            parts.append(
                text(
                    13,
                    middle,
                    "Accuracy (HOTA, %) \u2192 better",
                    muted,
                    12,
                    anchor="middle",
                    extra=turn,
                )
            )
    label = "HOTA against median time per frame, tracky and 14 other trackers, four datasets"
    return svg(668, label, theme, parts)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the figure in both themes."""
    parser = argparse.ArgumentParser(prog="python -m benchmarks.render_figures")
    parser.add_argument("results", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args(argv)
    results = json.loads(args.results.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        target = args.out_dir / f"accuracy-latency-{name}.svg"
        target.write_text(accuracy_latency(results, theme), encoding="utf-8")
        print(f"Wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
