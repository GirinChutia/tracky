"""Run adapters over scenes, time each update, and compare result files."""

import gc
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.adapters import Adapter, Registry
from benchmarks.scenes import Scene, SceneConfig, generate
from benchmarks.threads import thread_report

SCHEMA_VERSION = 1
HARNESS_VERSION = "2"
"""Change this when the way of timing changes, so old results are not compared."""

DEFAULT_REPEATS = 5
DEFAULT_WARMUP = 30
MIN_P99_FRAMES = 200
MIN_DIFF_NS = 500.0
"""Smaller median changes are timer noise, whatever their percentage."""
BUSY_LOAD = 0.5
"""Load per CPU above which timings are suspect."""

Clock = Callable[[], int]
Report = dict[str, Any]


class NotComparableError(Exception):
    """Two result files cannot be compared."""


def time_scene(
    adapter: Adapter, scene: Scene, warmup: int, clock: Clock = time.perf_counter_ns
) -> list[int]:
    """Run a new tracker over a scene and return nanoseconds per frame after warm-up.

    The input copy, tracker creation and output release are not timed.
    """
    update = adapter.create(scene.config)
    times: list[int] = []
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for index, frame in enumerate(scene.frames):
            dets = frame.dets.copy()
            timestamp = frame.timestamp
            camera = None
            if frame.camera is not None:
                camera = frame.camera.copy()
                camera.flags.writeable = False
            start = clock()
            output = update(dets, timestamp, camera)
            stop = clock()
            del output
            if index >= warmup:
                times.append(stop - start)
    finally:
        if gc_was_enabled:
            gc.enable()
    return times


def summarize(repeats: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Statistics in nanoseconds over the per-frame times of every repeat."""
    pooled = np.concatenate([np.asarray(r, dtype=np.float64) for r in repeats])
    medians = [float(np.median(r)) for r in repeats]
    median = float(np.median(pooled))
    frames = min(len(r) for r in repeats)
    return {
        "timed_frames": frames,
        "samples": len(pooled),
        "median_ns": median,
        "p99_ns": float(np.percentile(pooled, 99)),
        "p99_reliable": frames >= MIN_P99_FRAMES,
        "mean_ns": float(pooled.mean()),
        "repeat_medians_ns": medians,
        "spread": (max(medians) - min(medians)) / median if median > 0 else 0.0,
    }


def load_per_cpu() -> float | None:
    """The 1-minute load average divided by the CPU count, or None if unknown."""
    cpus = os.cpu_count()
    if sys.platform == "win32" or not cpus:
        return None
    try:
        return os.getloadavg()[0] / cpus
    except OSError:
        return None


def busy_message(report: Report) -> str | None:
    """Describe the load of a run if it was above BUSY_LOAD, else None."""
    load = report["load_per_cpu"]
    if not any(v is not None and v > BUSY_LOAD for v in load.values()):
        return None
    shown = ", ".join(f"{k} {'unknown' if v is None else f'{v:.2f}'}" for k, v in load.items())
    return f"machine was busy (load per CPU: {shown}); timings may be unreliable"


def cpu_model() -> str:
    """Best-effort CPU name. Never includes anything about the user or host name."""
    system = platform.system()
    try:
        if system == "Darwin":
            out = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            return out.stdout.strip()
        if system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or "unknown"


def environment() -> dict[str, Any]:
    """Facts about the machine and software. No host name, user name or paths."""
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "cpu": cpu_model(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy": np.__version__,
        "threads": thread_report(),
    }


def run_benchmark(
    registry: Registry,
    adapter_names: Sequence[str],
    scene_configs: dict[str, SceneConfig],
    *,
    repeats: int = DEFAULT_REPEATS,
    warmup: int = DEFAULT_WARMUP,
    clock: Clock = time.perf_counter_ns,
) -> Report:
    """Benchmark every adapter on every scene and return the report.

    Adapters take turns within each repeat, and the starting adapter rotates, so
    machine drift affects all of them alike.
    """
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be >= 1 and warmup >= 0")
    for name, config in scene_configs.items():
        if config.n_frames <= warmup:
            raise ValueError(f"scene {name!r} has no frames left after {warmup} warm-up frames")

    start_load = load_per_cpu()
    unavailable: list[dict[str, str]] = []
    adapters: list[Adapter] = []
    for name in dict.fromkeys(adapter_names):
        reason = registry.unavailable_reason(name)
        if reason is None:
            adapters.append(registry.get(name))
        else:
            unavailable.append({"adapter": name, "reason": reason})

    scenes = {name: generate(config) for name, config in scene_configs.items()}
    times: dict[tuple[str, str], list[list[int]]] = {
        (a.name, s): [] for s in scenes for a in adapters
    }
    for repeat in range(repeats):
        for scene_name, scene in scenes.items():
            shift = repeat % len(adapters) if adapters else 0
            for adapter in adapters[shift:] + adapters[:shift]:
                times[adapter.name, scene_name].append(time_scene(adapter, scene, warmup, clock))

    end_load = load_per_cpu()
    versions = {a.name: a.version for a in adapters}
    return {
        "schema_version": SCHEMA_VERSION,
        "harness_version": HARNESS_VERSION,
        "settings": {"repeats": repeats, "warmup": warmup},
        "environment": environment(),
        "load_per_cpu": {"start": start_load, "end": end_load},
        "scenes": {
            name: {
                # Lists, not tuples, so the report equals its JSON round trip.
                "config": {
                    k: list(v) if isinstance(v, tuple) else v
                    for k, v in asdict(scene.config).items()
                },
                "sha256": scene.digest(),
                "mean_detections": float(np.mean([len(f.dets) for f in scene.frames])),
            }
            for name, scene in scenes.items()
        },
        "results": [
            {
                "adapter": adapter,
                "adapter_version": versions[adapter],
                "scene": scene_name,
                **summarize(measured),
            }
            for (adapter, scene_name), measured in times.items()
        ],
        "unavailable": unavailable,
    }


@dataclass(frozen=True)
class Comparison:
    """Change in one adapter on one scene."""

    adapter: str
    scene: str
    old_ns: float
    new_ns: float
    change: float  # 0.10 means 10% slower
    verdict: str  # "slower", "faster", "within noise" or "same"


def _verdict(old: dict[str, Any], new: dict[str, Any], change: float, threshold: float) -> str:
    """A change counts only past the threshold and with repeat medians that do not overlap."""
    if abs(change) <= threshold or abs(new["median_ns"] - old["median_ns"]) <= MIN_DIFF_NS:
        return "same"
    if change > 0:
        apart = min(new["repeat_medians_ns"]) > max(old["repeat_medians_ns"])
        return "slower" if apart else "within noise"
    apart = max(new["repeat_medians_ns"]) < min(old["repeat_medians_ns"])
    return "faster" if apart else "within noise"


def compare(
    old: Report, new: Report, threshold: float = 0.10
) -> tuple[list[Comparison], list[str]]:
    """Compare two reports. Returns the comparisons and notes on anything left out.

    Raises NotComparableError when the files do not measure the same thing.
    """
    try:
        return _compare(old, new, threshold)
    except (KeyError, TypeError) as error:
        raise NotComparableError(f"not a benchmark result file (bad field {error})") from error


def _check_comparable(old: Report, new: Report) -> None:
    """Raise NotComparableError naming every difference that matters."""
    problems: list[str] = []
    for key, label in (("schema_version", "schema"), ("harness_version", "harness version")):
        if old[key] != new[key]:
            problems.append(f"{label} differs: {old[key]} and {new[key]}")
    old_env, new_env = old["environment"], new["environment"]
    problems.extend(
        f"machine type differs ({key}): {old_env[key]} and {new_env[key]}"
        for key in ("os", "machine", "cpu")
        if old_env[key] != new_env[key]
    )
    if old_env["threads"] != new_env["threads"]:
        problems.append("thread settings differ")
    if old["settings"]["warmup"] != new["settings"]["warmup"]:
        problems.append("warm-up frame count differs")
    for name in sorted(old["scenes"].keys() & new["scenes"].keys()):
        a, b = old["scenes"][name], new["scenes"][name]
        if a["config"] != b["config"] or a["sha256"] != b["sha256"]:
            problems.append(f"scene {name} differs")
    if problems:
        raise NotComparableError("; ".join(problems))


def _notes(old: Report, new: Report) -> list[str]:
    """Differences worth telling the reader that do not block a comparison."""
    old_env, new_env = old["environment"], new["environment"]
    notes = [
        f"{key} differs: {old_env[key]} and {new_env[key]}"
        for key in ("os_release", "python", "python_implementation", "numpy")
        if old_env[key] != new_env[key]
    ]
    if min(old["settings"]["repeats"], new["settings"]["repeats"]) < 3:
        notes.append("fewer than 3 repeats: run-to-run noise is poorly measured")
    for label, report in (("old", old), ("new", new)):
        message = busy_message(report)
        if message:
            notes.append(f"{label} run: {message}")
    old_keys = {(r["adapter"], r["scene"]) for r in old["results"]}
    new_keys = {(r["adapter"], r["scene"]) for r in new["results"]}
    for label, keys in (("only in old", old_keys - new_keys), ("only in new", new_keys - old_keys)):
        notes.extend(f"{label}: {adapter} on {scene}" for adapter, scene in sorted(keys))
    return notes


def _compare(old: Report, new: Report, threshold: float) -> tuple[list[Comparison], list[str]]:
    _check_comparable(old, new)
    notes = _notes(old, new)
    new_rows = {(r["adapter"], r["scene"]): r for r in new["results"]}
    comparisons: list[Comparison] = []
    for a in old["results"]:
        key = (a["adapter"], a["scene"])
        if key not in new_rows:
            continue
        b = new_rows[key]
        if a["adapter_version"] != b["adapter_version"]:
            notes.append(f"{key[0]} version: {a['adapter_version']} and {b['adapter_version']}")
        change = b["median_ns"] / a["median_ns"] - 1 if a["median_ns"] > 0 else 0.0
        comparisons.append(
            Comparison(
                adapter=key[0],
                scene=key[1],
                old_ns=a["median_ns"],
                new_ns=b["median_ns"],
                change=change,
                verdict=_verdict(a, b, change, threshold),
            )
        )
    if not comparisons:
        raise NotComparableError("no adapter and scene appear in both files")
    return comparisons, list(dict.fromkeys(notes))
