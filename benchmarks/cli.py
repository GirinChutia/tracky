"""The commands behind ``python -m benchmarks``.

Import this only after ``force_single_thread()``, because it loads NumPy.
"""

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from benchmarks import adapters, runner, scenes


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m benchmarks")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="time adapters on scenes")
    run.add_argument("--adapter", action="append", help="repeatable; default: all")
    run.add_argument("--scene", action="append", help="repeatable; default: all")
    run.add_argument("--repeats", type=int, default=runner.DEFAULT_REPEATS)
    run.add_argument("--warmup", type=int, default=runner.DEFAULT_WARMUP)
    run.add_argument("--json", type=Path, help="write the results to this file")
    listing = commands.add_parser("list", help="show adapters and scenes")
    for sub in (run, listing):
        sub.add_argument(
            "--plugin", action="append", default=[], help="module that registers adapters"
        )
    comparing = commands.add_parser("compare", help="compare two result files")
    comparing.add_argument("old", type=Path)
    comparing.add_argument("new", type=Path)
    comparing.add_argument("--threshold", type=float, default=0.10)
    return parser


def _compare(args: argparse.Namespace) -> int:
    try:
        old, new = (json.loads(p.read_text()) for p in (args.old, args.new))
        rows, notes = runner.compare(old, new, args.threshold)
    except (OSError, json.JSONDecodeError, runner.NotComparableError) as error:
        print(f"not comparable: {error}", file=sys.stderr)
        return 2
    for note in notes:
        print(f"note: {note}")
    adapter_width = _column("adapter", [row.adapter for row in rows])
    scene_width = _column("scene", [row.scene for row in rows])
    header = f"{'adapter':<{adapter_width}}{'scene':<{scene_width}}"
    print(f"{header}{'old ms':>10}{'new ms':>10}{'change':>9}  verdict")
    for row in rows:
        print(
            f"{row.adapter:<{adapter_width}}{row.scene:<{scene_width}}{row.old_ns / 1e6:>10.4f}"
            f"{row.new_ns / 1e6:>10.4f}{row.change:>+9.1%}  {row.verdict}"
        )
    return int(any(row.verdict == "slower" for row in rows))


def _column(title: str, values: Sequence[str]) -> int:
    """Width of a left-aligned column that leaves a space after its longest entry."""
    return max(14, *(len(value) + 2 for value in [title, *values]))


def _list() -> int:
    registry = adapters.REGISTRY
    print("adapters:")
    width = _column("", registry.names())
    for name in registry.names():
        reason = registry.unavailable_reason(name)
        status = f"unavailable ({reason})" if reason else registry.get(name).version
        print(f"  {name:<{width}}{status}")
    print("scenes:")
    width = _column("", list(scenes.PRESETS))
    for name, config in scenes.PRESETS.items():
        print(f"  {name:<{width}}{config.n_objects} objects, {config.n_frames} frames")
    return 0


def _print_report(report: runner.Report) -> None:
    for entry in report["unavailable"]:
        print(f"unavailable: {entry['adapter']} ({entry['reason']})")
    message = runner.busy_message(report)
    if message:
        print(f"WARNING: {message}")
    titles = (("dets", 8), ("median ms", 11), ("p99 ms", 10), ("mean ms", 10), ("spread", 8))
    header = "".join(f"{title:>{width}}" for title, width in titles)
    adapter_width = _column("adapter", [row["adapter"] for row in report["results"]])
    scene_width = _column("scene", [row["scene"] for row in report["results"]])
    print(f"{'adapter':<{adapter_width}}{'scene':<{scene_width}}{header}")
    for row in report["results"]:
        flag = "" if row["p99_reliable"] else "  p99 unreliable"
        print(
            f"{row['adapter']:<{adapter_width}}{row['scene']:<{scene_width}}"
            f"{report['scenes'][row['scene']]['mean_detections']:>8.1f}"
            f"{row['median_ns'] / 1e6:>11.4f}"
            f"{row['p99_ns'] / 1e6:>10.4f}{row['mean_ns'] / 1e6:>10.4f}"
            f"{row['spread']:>8.1%}{flag}"
        )


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    registry = adapters.REGISTRY
    chosen_adapters = args.adapter or registry.names()
    chosen_scenes = args.scene or list(scenes.PRESETS)
    for kind, chosen, known in (
        ("adapter", chosen_adapters, registry.names()),
        ("scene", chosen_scenes, list(scenes.PRESETS)),
    ):
        unknown = [name for name in chosen if name not in known]
        if unknown:
            parser.error(f"unknown {kind}: {', '.join(unknown)} (known: {', '.join(known)})")
    try:
        report = runner.run_benchmark(
            registry,
            chosen_adapters,
            {name: scenes.PRESETS[name] for name in chosen_scenes},
            repeats=args.repeats,
            warmup=args.warmup,
        )
    except ValueError as error:
        parser.error(str(error))
    _print_report(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return int(bool(args.adapter and report["unavailable"]))


def run_command(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments, run one command and return the exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "compare":
        return _compare(args)
    for module in args.plugin:
        importlib.import_module(module)
    return _list() if args.command == "list" else _run(args, parser)
