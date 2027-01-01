"""Compare a rerun with the published results.

Usage::

    python -m benchmarks.check_results benchmarks/results/published.json

Accuracy should agree closely. Small differences are normal, because detections vary slightly
between GPUs. Times depend on the computer, so the script compares how many times faster
tracky is than the fastest other tracker, and only reports it.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PUBLISHED = Path(__file__).resolve().parent.parent / "docs" / "benchmarks" / "results.json"
PRESET = "tracky-tracky"


def speedup(dataset: Mapping[str, Any]) -> float:
    """How many times faster tracky is than the fastest other tracker."""
    trackers = dataset["trackers"]
    fastest = float(trackers[dataset["fastest_other"]]["median_us"])
    return fastest / float(trackers[PRESET]["median_us"])


def compare(
    rerun: Mapping[str, Any], published: Mapping[str, Any], tolerance: float
) -> tuple[list[str], bool]:
    """Report lines, and whether every tracker's HOTA is within ``tolerance``."""
    lines: list[str] = []
    matches = True
    for key, ours in rerun["datasets"].items():
        theirs = published["datasets"].get(key)
        if theirs is None:
            lines.append(f"{ours['name']}: no published results to compare with")
            matches = False
            continue
        shared = [name for name in theirs["trackers"] if name in ours["trackers"]]
        if PRESET not in shared:
            lines.append(f"{ours['name']}: DIFFERS, {PRESET} is missing")
            matches = False
            continue
        gaps = {
            name: ours["trackers"][name]["HOTA"] - theirs["trackers"][name]["HOTA"]
            for name in shared
        }
        worst = max(gaps, key=lambda name: abs(gaps[name]))
        good = abs(gaps[worst]) <= tolerance and len(shared) == len(theirs["trackers"])
        matches = matches and good
        lines += [
            f"{ours['name']}: {'matches' if good else 'DIFFERS'}",
            f"  trackers compared     {len(shared)} of {len(theirs['trackers'])}",
            f"  tracky HOTA           {ours['trackers'][PRESET]['HOTA']:.2f} "
            f"(published {theirs['trackers'][PRESET]['HOTA']:.2f})",
            f"  largest HOTA change   {gaps[worst]:+.2f} ({worst})",
            f"  tracky speed          {speedup(ours):.0f} times the fastest other tracker "
            f"(published {speedup(theirs):.0f})",
        ]
    return lines, matches


def main(argv: Sequence[str] | None = None) -> int:
    """Print the comparison. The exit code is 1 if accuracy differs."""
    parser = argparse.ArgumentParser(prog="python -m benchmarks.check_results")
    parser.add_argument("rerun", type=Path, help="a file written by benchmarks.publish")
    parser.add_argument("--published", type=Path, default=PUBLISHED)
    parser.add_argument("--tolerance", type=float, default=0.3, help="in HOTA points")
    args = parser.parse_args(argv)
    lines, matches = compare(
        json.loads(args.rerun.read_text()), json.loads(args.published.read_text()), args.tolerance
    )
    print("\n".join(lines))
    return 0 if matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
