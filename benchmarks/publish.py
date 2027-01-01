"""Combine benchmark sessions into the one JSON file that the README figures are drawn from.

Usage, after ``benchmarks.compare`` and ``benchmarks.trackeval_scores``::

    python -m benchmarks.publish benchmarks/results/s1 benchmarks/results/s2 \
        benchmarks/results/s3 --power battery --out docs/benchmarks/results.json

Every session folder holds one folder per dataset. Accuracy is TrackEval's, from the first
session. Trackers are deterministic here, so the script stops if another session scored
differently. Times are the median over sessions of each session's median and 99th
percentile. The file holds scores and times only: no images, labels, detections or paths.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from benchmarks.datasets import DATASETS

PRESET = "tracky-tracky"
METRICS = ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW")
RESAMPLES = 10_000
SEED = 0

Counts = dict[str, NDArray[np.float64]]


def sequence_counts(sequences: Mapping[str, Mapping[str, Any]], names: Sequence[str]) -> Counts:
    """HOTA's counts as ``[sequence, threshold]`` arrays."""
    found = {
        key: np.array([sequences[name][key] for name in names], dtype=np.float64)
        for key in ("HOTA_TP", "HOTA_FN", "HOTA_FP", "AssA")
    }
    found["weighted_AssA"] = found["AssA"] * found["HOTA_TP"]
    return found


def hota(counts: Counts, weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """HOTA in percent for each row of ``weights``, how often each sequence is drawn.

    Sequences are combined as in TrackEval: detection counts are summed, and association
    accuracy is averaged with the true positives as weights, at each threshold.
    """
    tp = weights @ counts["HOTA_TP"]
    total = tp + weights @ counts["HOTA_FN"] + weights @ counts["HOTA_FP"]
    deta = tp / np.maximum(1.0, total)
    assa = (weights @ counts["weighted_AssA"]) / np.maximum(1.0, tp)
    result: NDArray[np.float64] = 100.0 * np.sqrt(deta * assa).mean(axis=1)
    return result


def paired_difference(ours: Counts, theirs: Counts) -> dict[str, Any]:
    """HOTA difference with a 95% percentile interval from resampling whole sequences."""
    count = len(ours["HOTA_TP"])
    everything = np.ones((1, count))
    alone = np.eye(count)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(count, np.full(count, 1.0 / count), size=RESAMPLES).astype(float)
    differences = hota(ours, weights) - hota(theirs, weights)
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "delta": round(float((hota(ours, everything) - hota(theirs, everything))[0]), 3),
        "ci95": [round(float(low), 3), round(float(high), 3)],
        "per_sequence": [round(float(x), 3) for x in hota(ours, alone) - hota(theirs, alone)],
    }


def _load(folder: Path) -> dict[str, Any]:
    report: dict[str, Any] = json.loads((folder / "results.json").read_text())
    return report


def combine_dataset(folders: Sequence[Path]) -> dict[str, Any]:
    """One dataset's scores, times and comparison from the same run in each session."""
    reports = [_load(folder) for folder in folders]
    scored = json.loads((folders[0] / "trackeval.json").read_text())["trackers"]
    rows = [{row["tracker"]: row for row in report["results"]} for report in reports]
    everywhere = set(scored).intersection(*rows)
    left_out = sorted(set(scored).union(*rows) - everywhere)
    if PRESET in left_out or all(name.startswith("tracky-") for name in everywhere):
        raise SystemExit(f"{folders[0].name}: missing from a session: {', '.join(left_out)}")
    if left_out:
        print(f"{folders[0].name}: left out, missing from a session: {', '.join(left_out)}")
    rows = [{name: row for name, row in found.items() if name in everywhere} for found in rows]
    for other in rows[1:]:
        for name, row in rows[0].items():
            if any(abs(row[key] - other[name][key]) > 1e-9 for key in METRICS):
                raise SystemExit(f"{name}: scores differ between sessions in {folders[0].name}")
    names = reports[0]["settings"]["sequence_names"]
    trackers: dict[str, Any] = {}
    for name in rows[0]:
        combined = scored[name]["combined"]
        medians = [1000.0 * session[name]["median_ms"] for session in rows]
        tails = [1000.0 * session[name]["p99_ms"] for session in rows]
        trackers[name] = {
            "version": rows[0][name]["version"],
            **{key: round(combined[key], 4) for key in METRICS},
            "median_us": round(statistics.median(medians), 3),
            "median_us_sessions": [round(value, 3) for value in medians],
            "p99_us": round(statistics.median(tails), 3),
            "p99_us_sessions": [round(value, 3) for value in tails],
        }
    others = [name for name in trackers if not name.startswith("tracky-")]
    best = max(others, key=lambda name: trackers[name]["HOTA"])
    fastest = min(others, key=lambda name: trackers[name]["median_us"])
    ours = sequence_counts(scored[PRESET]["sequences"], names)
    theirs = sequence_counts(scored[best]["sequences"], names)
    return {
        "frames": reports[0]["settings"]["total_frames"],
        "timed_frames": reports[0]["timed_frames"],
        "sequences": names,
        "best_other": best,
        "fastest_other": fastest,
        "difference": paired_difference(ours, theirs),
        "max_scorer_gap": max(
            abs(rows[0][name][key] - scored[name]["combined"][key])
            for name in trackers
            for key in ("HOTA", "DetA", "AssA", "MOTA", "IDF1")
        ),
        "trackers": dict(sorted(trackers.items(), key=lambda item: -item[1]["HOTA"])),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Write the published results file."""
    parser = argparse.ArgumentParser(prog="python -m benchmarks.publish")
    parser.add_argument("sessions", type=Path, nargs="+", help="one folder per session")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--power", choices=("mains", "battery", "unknown"), default="unknown")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    environment = _load(args.sessions[0] / args.datasets[0])["environment"]
    published = {
        "schema_version": 1,
        "cpu": environment["cpu"],
        "platform": environment["platform"],
        "power": args.power,
        "python": environment["python"],
        "numpy": environment["numpy"],
        "tracky_git_commit": environment["tracky_git_commit"],
        "tracky_git_dirty": environment["tracky_git_dirty"],
        "scorer": "TrackEval 12c8791",
        "sessions": len(args.sessions),
        "bootstrap": {"unit": "sequence", "resamples": RESAMPLES, "seed": SEED},
        "datasets": {
            key: {"name": found.name, "split": found.split}
            | combine_dataset([session / key for session in args.sessions])
            for key, found in DATASETS.items()
            if key in args.datasets
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(published, indent=1) + "\n")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
