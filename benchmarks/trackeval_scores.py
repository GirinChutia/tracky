"""Score ``benchmarks.compare`` track files with TrackEval, the reference HOTA scorer.

Needs its own environment, because TrackEval needs NumPy below 1.24. See
``benchmarks/README.md``::

    python -m benchmarks.trackeval_scores --results benchmarks/results/s1/mot20 \
        --gt MOT20/train

Reads the split and the sequences from ``results.json``, scores ``tracks/``, and writes
``trackeval.json`` next to them. For every tracker and sequence it keeps the counts that
HOTA is made of at each of the 19 thresholds, so sequences can be combined and resampled
exactly as TrackEval combines them.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HOTA_FIELDS = ("HOTA_TP", "HOTA_FN", "HOTA_FP", "AssA")
CLEAR_FIELDS = ("CLR_TP", "CLR_FN", "CLR_FP", "IDSW")
IDENTITY_FIELDS = ("IDTP", "IDFN", "IDFP")


def write_ground_truth(source: Path, target: Path, sequences: Sequence[dict[str, Any]]) -> None:
    """Copy the ground truth of the evaluated frames of each sequence into ``target``."""
    for sequence in sequences:
        first, last = int(sequence["first_frame"]), int(sequence["last_frame"])
        lines = (source / sequence["name"] / "gt" / "gt.txt").read_text().splitlines()
        kept = [line for line in lines if line and first <= int(float(line.split(",")[0])) <= last]
        folder = target / sequence["name"] / "gt"
        folder.mkdir(parents=True)
        (folder / "gt.txt").write_text("\n".join(kept) + "\n")


def benchmark_rules(dataset: str) -> str:
    """The TrackEval benchmark whose rules apply. MOT20 ignores one more class than the others."""
    return "MOT20" if dataset == "mot20" else "MOT17"


def score(results: Path, ground_truth: Path) -> dict[str, Any]:
    """TrackEval's per-sequence counts for every tracker in ``results``."""
    import trackeval  # type: ignore[import-not-found]  # noqa: PLC0415

    report = json.loads((results / "results.json").read_text())
    sequences = report["settings"]["sequences"]
    trackers = [row["tracker"] for row in report["results"]]
    quiet = {"PRINT_CONFIG": False}
    with tempfile.TemporaryDirectory() as folder:
        write_ground_truth(ground_truth, Path(folder), sequences)
        data = trackeval.datasets.MotChallenge2DBox(
            quiet
            | {
                "GT_FOLDER": folder,
                "BENCHMARK": benchmark_rules(report["dataset"]),
                "TRACKERS_FOLDER": str(results / "tracks"),
                "TRACKER_SUB_FOLDER": "",
                "TRACKERS_TO_EVAL": trackers,
                "CLASSES_TO_EVAL": ["pedestrian"],
                "SKIP_SPLIT_FOL": True,
                "SEQ_INFO": {item["name"]: int(item["last_frame"]) for item in sequences},
            }
        )
        outputs = ("PRINT_RESULTS", "OUTPUT_SUMMARY", "OUTPUT_DETAILED", "PLOT_CURVES")
        evaluator = trackeval.Evaluator(
            quiet
            | dict.fromkeys(outputs, False)
            | {
                "TIME_PROGRESS": False,
                "LOG_ON_ERROR": None,
                "USE_PARALLEL": True,
                "NUM_PARALLEL_CORES": 2,
            }
        )
        metrics = [
            trackeval.metrics.HOTA(),
            trackeval.metrics.CLEAR(quiet),
            trackeval.metrics.Identity(quiet),
        ]
        found, _ = evaluator.evaluate([data], metrics)
    scored: dict[str, Any] = {}
    for tracker, by_sequence in found["MotChallenge2DBox"].items():
        scored[tracker] = {"combined": {}, "sequences": {}}
        for name, classes in by_sequence.items():
            result = classes["pedestrian"]
            hota, clear, identity = result["HOTA"], result["CLEAR"], result["Identity"]
            if name == "COMBINED_SEQ":
                scored[tracker]["combined"] = {
                    **{key: 100 * float(hota[key].mean()) for key in ("HOTA", "DetA", "AssA")},
                    "MOTA": 100 * float(clear["MOTA"]),
                    "IDF1": 100 * float(identity["IDF1"]),
                    "IDSW": int(clear["IDSW"]),
                }
                continue
            scored[tracker]["sequences"][name] = {
                **{key: [float(x) for x in hota[key]] for key in HOTA_FIELDS},
                **{key: int(clear[key]) for key in CLEAR_FIELDS},
                **{key: int(identity[key]) for key in IDENTITY_FIELDS},
            }
    return {"scorer": "TrackEval 12c8791", "dataset": report["dataset"], "trackers": scored}


def main(argv: Sequence[str] | None = None) -> int:
    """Score one results folder."""
    parser = argparse.ArgumentParser(prog="python -m benchmarks.trackeval_scores")
    parser.add_argument("--results", type=Path, required=True, help="a compare output folder")
    parser.add_argument("--gt", type=Path, required=True, help="folder of sequence folders")
    args = parser.parse_args(argv)
    scored = score(args.results, args.gt)
    target = args.results / "trackeval.json"
    target.write_text(json.dumps(scored) + "\n")
    print(f"Wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
