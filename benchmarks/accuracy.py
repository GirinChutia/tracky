"""Accuracy on a dataset in MOTChallenge format, such as the MOT17 training set.

Two steps, because TrackEval needs an old NumPy and so its own environment. See
"Accuracy" in ``benchmarks/README.md``.

    python -m benchmarks.accuracy track DATASET RESULTS --detector SDP
    python -m benchmarks.accuracy score DATASET RESULTS --detector SDP
"""

import argparse
import configparser
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

TRACKERS = ("botsort", "bytetrack", "cbiou", "ocsort", "sfsort", "sort", "tracky")
# Results with the camera motion of each frame come from ``benchmarks.camera_accuracy``.
CAMERA_TRACKERS = ("botsort+camera", "bytetrack+camera", "ocsort+camera", "tracky+camera")
COLUMNS = ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "FP", "FN")


def sequences(dataset: Path, detector: str | None) -> list[Path]:
    """The sequence folders, only those named ``*-detector`` if one is given."""
    found = sorted(
        path.parent
        for path in dataset.glob("*/seqinfo.ini")
        if detector is None or path.parent.name.endswith(f"-{detector}")
    )
    if not found:
        raise SystemExit(f"no sequences for detector {detector!r} in {dataset}")
    return found


def track_sequence(folder: Path, preset: str) -> str:
    """Results of ``preset`` at default settings, in MOTChallenge format."""
    import tracky  # noqa: PLC0415 (scoring does not need it)

    parser = configparser.ConfigParser()
    parser.read(folder / "seqinfo.ini")
    info = parser["Sequence"]
    # frame, id, left, top, width, height, score
    table: NDArray[np.float64] = np.loadtxt(
        folder / "det" / "det.txt", delimiter=",", usecols=range(7), ndmin=2
    )
    size = (float(info["imWidth"]), float(info["imHeight"]))
    tracker = tracky.Tracker(preset, fps=float(info["frameRate"]), image_size=size)
    lines = []
    for frame in range(1, int(info["seqLength"]) + 1):
        rows = table[table[:, 0] == frame]
        corner, size, score = rows[:, 2:4], rows[:, 4:6], rows[:, 6]
        tracks = tracker.update(boxes=np.c_[corner, corner + size], scores=score)
        for track, (x1, y1, x2, y2) in zip(tracks.ids, tracks.boxes.tolist(), strict=True):
            lines.append(
                f"{frame},{track},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,-1,-1,-1"
            )
    return "".join(f"{line}\n" for line in lines)


def track(dataset: Path, results: Path, detector: str | None, trackers: Sequence[str]) -> None:
    """Write ``results/TRACKER/SEQUENCE.txt`` for every tracker and sequence."""
    for name in trackers:
        folder = results / name
        folder.mkdir(parents=True, exist_ok=True)
        for sequence in sequences(dataset, detector):
            (folder / f"{sequence.name}.txt").write_text(track_sequence(sequence, name))


def score(
    dataset: Path, results: Path, detector: str | None, trackers: Sequence[str]
) -> dict[str, dict[str, tuple[float, ...]]]:
    """``{tracker: {sequence: COLUMNS}}`` from TrackEval; ``COMBINED_SEQ`` is all of them."""
    import trackeval  # type: ignore[import-not-found]  # noqa: PLC0415

    quiet = {"PRINT_CONFIG": False}
    data = trackeval.datasets.MotChallenge2DBox(
        quiet
        | {
            "GT_FOLDER": str(dataset),
            "TRACKERS_FOLDER": str(results),
            "TRACKER_SUB_FOLDER": "",
            "TRACKERS_TO_EVAL": list(trackers),
            "CLASSES_TO_EVAL": ["pedestrian"],
            "SKIP_SPLIT_FOL": True,
            "SEQ_INFO": {path.name: None for path in sequences(dataset, detector)},
        }
    )
    outputs = ("PRINT_RESULTS", "OUTPUT_SUMMARY", "OUTPUT_DETAILED", "PLOT_CURVES")
    evaluator = trackeval.Evaluator(
        quiet | dict.fromkeys(outputs, False) | {"TIME_PROGRESS": False, "LOG_ON_ERROR": None}
    )
    metrics = [
        trackeval.metrics.HOTA(),
        trackeval.metrics.CLEAR(quiet),
        trackeval.metrics.Identity(quiet),
    ]
    found, _ = evaluator.evaluate([data], metrics)
    return {
        name: {sequence: _columns(result["pedestrian"]) for sequence, result in by_sequence.items()}
        for name, by_sequence in found["MotChallenge2DBox"].items()
    }


def _columns(result: dict[str, Any]) -> tuple[float, ...]:
    hota, clear, identity = result["HOTA"], result["CLEAR"], result["Identity"]
    shares = [hota[name].mean() for name in ("HOTA", "DetA", "AssA")]
    shares += [clear["MOTA"], identity["IDF1"]]
    return (*(100 * float(x) for x in shares), clear["IDSW"], clear["CLR_FP"], clear["CLR_FN"])


def _print(scores: dict[str, dict[str, tuple[float, ...]]]) -> None:
    print(f"{'tracker':<12}{'sequence':<20}" + "".join(f"{name:>7}" for name in COLUMNS))
    for name, by_sequence in scores.items():
        for sequence in sorted(by_sequence, key=lambda s: (s == "COMBINED_SEQ", s)):
            row = by_sequence[sequence]
            label = "all" if sequence == "COMBINED_SEQ" else sequence
            shares = "".join(f"{value:>7.1f}" for value in row[:5])
            print(f"{name:<12}{label:<20}{shares}" + "".join(f"{value:>7.0f}" for value in row[5:]))


def parser() -> argparse.ArgumentParser:
    """The command line of ``python -m benchmarks.accuracy``."""
    found = argparse.ArgumentParser(prog="python -m benchmarks.accuracy")
    found.add_argument("step", choices=["track", "score"])
    found.add_argument("dataset", type=Path, help="folder that holds the sequence folders")
    found.add_argument("results", type=Path, help="folder for the tracks")
    found.add_argument("--detector", help="only sequences whose name ends in -DETECTOR")
    found.add_argument(
        "--tracker",
        action="append",
        choices=(*TRACKERS, *CAMERA_TRACKERS),
        help="can be repeated; the -camera ones are only scored",
    )
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments and run one step."""
    cli = parser()
    args = cli.parse_args(argv)
    trackers = args.tracker or TRACKERS
    if args.step == "track":
        if any(name in CAMERA_TRACKERS for name in trackers):
            cli.error(
                "the trackers with camera motion are made by benchmarks.camera_accuracy, "
                "not by track"
            )
        track(args.dataset, args.results, args.detector, trackers)
    else:
        _print(score(args.dataset, args.results, args.detector, trackers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
