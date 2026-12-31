r"""Render transparent light/dark Pareto SVGs from four ``benchmarks.compare`` runs.

Usage::

    python -m benchmarks.render_pareto \
        --mot20 results/mot20/results.json \
        --dancetrack results/dancetrack/results.json \
        --sportsmot results/sportsmot/results.json \
        --mot17 results/mot17/results.json \
        --out-dir docs/assets
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


@dataclass(frozen=True)
class _PanelSpec:
    key: str
    name: str
    split: str
    ymin: float
    ymax: float


PANELS: tuple[_PanelSpec, ...] = (
    _PanelSpec("mot20", "MOT20", "half-val", 55.0, 75.0),
    _PanelSpec("dancetrack", "DanceTrack", "val", 40.0, 60.0),
    _PanelSpec("sportsmot", "SportsMOT", "val", 65.0, 85.0),
    _PanelSpec("mot17", "MOT17", "half-val", 45.0, 65.0),
)

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#ffffff",
        "title": "#1f2328",
        "sub": "#59636e",
        "axis": "#59636e",
        "grid": "#d1d9e0",
        "teal": "#0d9488",
        "teal_text": "#0f766e",
        "other": "#59636e",
        "best_other": "#1f2328",
    },
    "dark": {
        "bg": "#0d1117",
        "title": "#f0f6fc",
        "sub": "#9198a1",
        "axis": "#9198a1",
        "grid": "#30363d",
        "teal": "#2dd4bf",
        "teal_text": "#2dd4bf",
        "other": "#9198a1",
        "best_other": "#f0f6fc",
    },
}

XTICKS: tuple[tuple[int, str], ...] = (
    (1, "10"),
    (2, "100"),
    (3, "1k"),
    (4, "10k"),
    (5, "100k"),
    (6, "1M"),
)


def _load_results(path: Path) -> list[tuple[str, float, float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("results") or data.get("trackers") or []
    points: list[tuple[str, float, float]] = []
    for row in rows:
        name = str(row["tracker"])
        hota = float(row["HOTA"])
        fps = float(row["FPS"])
        points.append((name, hota, fps))
    return points


def _diamond(cx: float, cy: float, r: float, fill: str) -> str:
    pts = f"{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} {cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}"
    return f'<polygon points="{pts}" fill="{fill}"/>'


def render_svg(
    datasets: dict[str, list[tuple[str, float, float]]],
    theme: dict[str, str],
) -> str:
    """Return a transparent, theme-matched 2x2 Pareto SVG string."""
    width, height = 800, 540
    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" '
            'aria-label="HOTA against frames per second for 25 trackers across '
            'MOT20, DanceTrack, SportsMOT, and MOT17">'
        ),
        f'<rect width="{width}" height="{height}" rx="8" fill="{theme["bg"]}"/>',
        # Top legend (transparent background)
        _diamond(20, 18, 5.2, theme["teal"]),
        (
            f'<text x="31" y="22.5" font-family="{FONT}" font-size="12.5" '
            f'font-weight="600" fill="{theme["title"]}">tracky, default preset</text>'
        ),
        (
            f'<circle cx="196" cy="18" r="4.2" fill="none" stroke="{theme["teal"]}" '
            'stroke-width="1.6"/>'
        ),
        (
            f'<text x="206" y="22.5" font-family="{FONT}" font-size="12.5" '
            f'fill="{theme["sub"]}">other tracky presets</text>'
        ),
        f'<circle cx="352" cy="18" r="4.0" fill="{theme["other"]}" opacity="0.82"/>',
        (
            f'<text x="362" y="22.5" font-family="{FONT}" font-size="12.5" '
            f'fill="{theme["sub"]}">trackers from other packages</text>'
        ),
    ]

    col_x = ((54.0, 384.0), (450.0, 780.0))
    row_y = ((64.0, 244.0), (308.0, 488.0))
    xmin_exp, xmax_exp = 1.0, 6.0

    for idx, panel in enumerate(PANELS):
        col, row = idx % 2, idx // 2
        ax0, ax1 = col_x[col]
        ay0, ay1 = row_y[row]
        aw, ah = ax1 - ax0, ay1 - ay0
        points = datasets[panel.key]

        def map_x(fps: float, x0: float = ax0, w: float = aw) -> float:
            exp = math.log10(max(fps, 10.0))
            return x0 + ((exp - xmin_exp) / (xmax_exp - xmin_exp)) * w

        def map_y(
            hota: float,
            y1: float = ay1,
            h: float = ah,
            spec: _PanelSpec = panel,
        ) -> float:
            if not (spec.ymin <= hota <= spec.ymax):
                raise ValueError(f"{spec.key}: HOTA {hota:.2f} outside [{spec.ymin}, {spec.ymax}]")
            return y1 - ((hota - spec.ymin) / (spec.ymax - spec.ymin)) * h

        # Panel title
        parts.append(
            f'<text x="{ax0:.1f}" y="{ay0 - 12:.1f}" font-family="{FONT}" '
            f'font-size="13.5" fill="{theme["title"]}">'
            f'<tspan font-weight="700">{panel.name}</tspan>'
            f'<tspan fill="{theme["sub"]}"> {panel.split}</tspan></text>'
        )

        # Horizontal gridlines and Y ticks (every 5 HOTA points)
        for step in range(5):
            yt = panel.ymin + 5.0 * step
            yy = map_y(yt)
            parts.append(
                f'<line x1="{ax0:.1f}" y1="{yy:.1f}" x2="{ax1:.1f}" y2="{yy:.1f}" '
                f'stroke="{theme["grid"]}" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{ax0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" '
                f'font-family="{FONT}" font-size="11.5" fill="{theme["axis"]}">'
                f"{int(yt)}</text>"
            )

        # Bottom axis spine and X ticks
        parts.append(
            f'<line x1="{ax0:.1f}" y1="{ay1:.1f}" x2="{ax1:.1f}" y2="{ay1:.1f}" '
            f'stroke="{theme["axis"]}" stroke-width="1.1"/>'
        )
        for exp, label in XTICKS:
            xx = map_x(10.0**exp)
            parts.append(
                f'<line x1="{xx:.1f}" y1="{ay1:.1f}" x2="{xx:.1f}" y2="{ay1 + 4.5:.1f}" '
                f'stroke="{theme["axis"]}" stroke-width="1.1"/>'
            )
            parts.append(
                f'<text x="{xx:.1f}" y="{ay1 + 18:.1f}" text-anchor="middle" '
                f'font-family="{FONT}" font-size="11.5" fill="{theme["axis"]}">'
                f"{label}</text>"
            )

        # Axis titles: Y on left column, X on bottom row
        if col == 0:
            ymid = (ay0 + ay1) / 2.0
            parts.append(
                f'<text x="16" y="{ymid:.1f}" text-anchor="middle" '
                f'transform="rotate(-90 16 {ymid:.1f})" font-family="{FONT}" '
                f'font-size="12" fill="{theme["axis"]}">HOTA</text>'
            )
        if row == 1:
            xmid = (ax0 + ax1) / 2.0
            parts.append(
                f'<text x="{xmid:.1f}" y="{ay1 + 38:.1f}" text-anchor="middle" '
                f'font-family="{FONT}" font-size="12" fill="{theme["axis"]}">'
                "Frames per second, one thread (log scale)</text>"
            )

        others = [p for p in points if not p[0].startswith("tracky-")]
        tracky_other = [p for p in points if p[0].startswith("tracky-") and p[0] != "tracky-tracky"]
        flagship = next(p for p in points if p[0] == "tracky-tracky")
        best_other = max(others, key=lambda p: p[1])

        # Other packages
        for name, hota, fps in others:
            cx, cy = map_x(fps), map_y(hota)
            if name == best_other[0]:
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.4" '
                    f'fill="{theme["best_other"]}" opacity="0.92"/>'
                )
            else:
                parts.append(
                    f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.6" '
                    f'fill="{theme["other"]}" opacity="0.72"/>'
                )

        # Other tracky presets
        for _, hota, fps in tracky_other:
            cx, cy = map_x(fps), map_y(hota)
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.8" fill="none" '
                f'stroke="{theme["teal"]}" stroke-width="1.5" opacity="0.88"/>'
            )

        # Flagship diamond
        fx, fy = map_x(flagship[2]), map_y(flagship[1])
        parts.append(_diamond(fx, fy, 6.2, theme["teal"]))

        # Two clean numeric labels per panel (zero clutter)
        bx, by = map_x(best_other[2]), map_y(best_other[1])
        parts.append(
            f'<text x="{bx:.1f}" y="{by - 10:.1f}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="12" font-weight="700" '
            f'fill="{theme["best_other"]}">{best_other[1]:.2f}</text>'
        )
        parts.append(
            f'<text x="{fx:.1f}" y="{fy - 11:.1f}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="12" font-weight="700" '
            f'fill="{theme["teal_text"]}">{flagship[1]:.2f}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for generating light and dark Pareto SVGs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mot20", type=Path, required=True)
    parser.add_argument("--dancetrack", type=Path, required=True)
    parser.add_argument("--sportsmot", type=Path, required=True)
    parser.add_argument("--mot17", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args(argv)

    datasets = {
        "mot20": _load_results(args.mot20),
        "dancetrack": _load_results(args.dancetrack),
        "sportsmot": _load_results(args.sportsmot),
        "mot17": _load_results(args.mot17),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        out = args.out_dir / f"pareto-{name}.svg"
        out.write_text(render_svg(datasets, theme), encoding="utf-8")
        print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
