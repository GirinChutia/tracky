"""Tests for the runner, adapters and command line. None depend on real speed."""

import copy
import gc
import getpass
import json
import platform
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from benchmarks import runner
from benchmarks.__main__ import main
from benchmarks.adapters import REGISTRY, GreedyIouTracker, Registry, Update
from benchmarks.scenes import PRESETS, Scene, SceneConfig, generate
from benchmarks.threads import THREAD_VARS

CONFIG = SceneConfig(seed=3, n_objects=5, n_frames=12)


class FakeClock:
    """A clock that only moves when told to."""

    def __init__(self) -> None:
        """Start at zero."""
        self.now = 0

    def __call__(self) -> int:
        """Return the current time in nanoseconds."""
        return self.now


class FakeAdapter:
    """Advances the fake clock by a known delay on each call."""

    version = "9"

    def __init__(
        self,
        name: str,
        clock: FakeClock,
        delay: Callable[[int], int],
        log: list[str] | None = None,
    ) -> None:
        """Take a delay in nanoseconds for each call number."""
        self.name = name
        self.clock = clock
        self.delay = delay
        self.log = [] if log is None else log
        self.gc_states: list[bool] = []
        self.seen: list[NDArray[np.float32]] = []
        self.cameras: list[NDArray[np.float32] | None] = []

    def create(self, scene_config: SceneConfig) -> Update:
        """Return a fresh update function."""
        self.log.append(self.name)
        calls = 0

        def update(
            dets: NDArray[np.float32], timestamp: float, camera: NDArray[np.float32] | None
        ) -> object:
            nonlocal calls
            self.gc_states.append(gc.isenabled())
            self.seen.append(dets.copy())
            self.cameras.append(camera)
            dets[:] = -1  # must not reach the scene or another adapter
            self.clock.now += self.delay(calls)
            calls += 1
            return None

        return update


class FailingAdapter:
    """Raises on the first update."""

    name = "failing"
    version = "1"

    def create(self, scene_config: SceneConfig) -> Update:
        """Return the failing function."""

        def update(
            dets: NDArray[np.float32], timestamp: float, camera: NDArray[np.float32] | None
        ) -> object:
            raise RuntimeError("boom")

        return update


def _report(median: float = 100_000.0, spread: float = 1000.0) -> runner.Report:
    clock = FakeClock()
    registry = Registry()
    registry.register(FakeAdapter("fake", clock, lambda i: int(median)))
    report = runner.run_benchmark(
        registry, ["fake"], {"tiny": CONFIG}, repeats=3, warmup=2, clock=clock
    )
    row = report["results"][0]
    row["median_ns"] = median
    row["repeat_medians_ns"] = [median - spread, median, median + spread]
    return report


def test_warmup_is_excluded_and_statistics_are_right() -> None:
    clock = FakeClock()
    adapter = FakeAdapter("a", clock, lambda i: 10**9 if i < 2 else (i - 1) * 100)
    times = runner.time_scene(adapter, generate(CONFIG), warmup=2, clock=clock)
    assert times == [100 * k for k in range(1, 11)]
    stats = runner.summarize([times, [2 * t for t in times]])
    assert stats["repeat_medians_ns"] == [550.0, 1100.0]
    assert stats["median_ns"] == 750.0
    assert stats["mean_ns"] == 825.0
    assert stats["p99_ns"] == pytest.approx(np.percentile(times + [2 * t for t in times], 99))
    assert stats["spread"] == pytest.approx(550 / 750)
    assert (stats["timed_frames"], stats["samples"]) == (10, 20)
    assert not stats["p99_reliable"]
    assert runner.summarize([[1] * 200])["p99_reliable"]


def test_adapters_interleave_and_get_their_own_input() -> None:
    clock = FakeClock()
    log: list[str] = []
    registry = Registry()
    a = FakeAdapter("a", clock, lambda i: 100, log)
    b = FakeAdapter("b", clock, lambda i: 300, log)
    registry.register(a)
    registry.register(b)
    report = runner.run_benchmark(
        registry, ["a", "b"], {"tiny": CONFIG}, repeats=3, warmup=2, clock=clock
    )
    assert log == ["a", "b", "b", "a", "a", "b"]
    assert [r["median_ns"] for r in report["results"]] == [100.0, 300.0]
    assert not any(a.gc_states + b.gc_states)
    expected = [f.dets for f in generate(CONFIG).frames] * 3
    for adapter in (a, b):
        for got, want in zip(adapter.seen, expected, strict=True):
            np.testing.assert_array_equal(got, want)
    assert report["scenes"]["tiny"]["sha256"] == generate(CONFIG).digest()


@pytest.mark.parametrize("enabled", [True, False])
def test_gc_is_restored_when_an_adapter_raises(enabled: bool) -> None:
    was_enabled = gc.isenabled()
    try:
        (gc.enable if enabled else gc.disable)()
        with pytest.raises(RuntimeError, match="boom"):
            runner.time_scene(FailingAdapter(), generate(CONFIG), warmup=0)
        assert gc.isenabled() is enabled
    finally:
        (gc.enable if was_enabled else gc.disable)()


def test_unavailable_adapter_is_reported() -> None:
    class Missing(FailingAdapter):
        """An adapter whose package does not exist."""

        name = "missing"

    registry = Registry()
    registry.register(Missing(), requires=("tracky_no_such_module",))
    report = runner.run_benchmark(registry, ["missing"], {"tiny": CONFIG}, repeats=1, warmup=2)
    assert report["results"] == []
    assert report["unavailable"] == [
        {"adapter": "missing", "reason": "missing module: tracky_no_such_module"}
    ]
    with pytest.raises(ValueError, match="already registered"):
        registry.register(Missing())


def test_json_round_trip_holds_no_identity(tmp_path: Path) -> None:
    report = runner.run_benchmark(
        REGISTRY, ["noop", "greedy-iou"], {"tiny": CONFIG}, repeats=2, warmup=2
    )
    text = json.dumps(report)
    assert json.loads(text) == report
    private = {platform.node(), platform.node().split(".")[0], getpass.getuser()}
    for word in private - {""}:
        assert not re.search(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])", text, re.I)
    assert str(Path.home()) not in text
    assert str(tmp_path) not in text
    env = report["environment"]
    assert env["numpy"] == np.__version__
    assert env["cpu"]


def test_compare_verdicts() -> None:
    old = _report()
    for new_median, verdict in [(150_000, "slower"), (60_000, "faster"), (104_000, "same")]:
        rows, _ = runner.compare(old, _report(new_median))
        assert [r.verdict for r in rows] == [verdict]
    rows, _ = runner.compare(old, _report(130_000, spread=40_000))
    assert rows[0].verdict == "within noise"
    rows, _ = runner.compare(old, _report(150_000), threshold=0.6)
    assert rows[0].verdict == "same"
    rows, _ = runner.compare(_report(100, spread=0), _report(200, spread=0))
    assert rows[0].verdict == "same"  # below the timer floor


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("harness_version",), "0"),
        (("environment", "cpu"), "another cpu"),
        (("environment", "machine"), "other"),
        (("scenes", "tiny", "sha256"), "0"),
        (("scenes", "tiny", "config", "seed"), 99),
        (("results",), []),
    ],
)
def test_compare_refuses_different_setups(path: tuple[str, ...], value: object) -> None:
    old = _report()
    new = copy.deepcopy(old)
    target = new
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(runner.NotComparableError):
        runner.compare(old, new)


def test_compare_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    files = {"old": _report(), "slow": _report(150_000), "other": {"schema_version": 1}}
    for name, report in files.items():
        (tmp_path / name).write_text(json.dumps(report))
    old = str(tmp_path / "old")
    assert main(["compare", old, old]) == 0
    assert main(["compare", old, str(tmp_path / "slow")]) == 1
    assert main(["compare", old, str(tmp_path / "other")]) == 2
    assert "not comparable" in capsys.readouterr().err


def test_command_line_run_and_list(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in THREAD_VARS:
        monkeypatch.setenv(name, "8")
    out = tmp_path / "out.json"
    args = ["run", "--adapter", "noop", "--scene", "empty", "--repeats", "1", "--json", str(out)]
    assert main(args) == 0
    report = json.loads(out.read_text())
    assert set(report["environment"]["threads"]["variables"].values()) == {"1"}
    assert report["scenes"]["empty"]["config"]["seed"] == PRESETS["empty"].seed
    assert main(["list"]) == 0
    assert "greedy-iou" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["run", "--scene", "nope"])


@pytest.mark.parametrize(
    "name", ["botsort", "bytetrack", "cbiou", "ocsort", "sfsort", "sort", "tracky"]
)
def test_tracky_adapters_track(name: str) -> None:
    adapter = REGISTRY.get(f"tracky-{name}")
    assert REGISTRY.unavailable_reason(f"tracky-{name}") is None
    assert adapter.version
    update = adapter.create(CONFIG)
    dets = np.array([[0, 0, 10, 10, 1, 0]], dtype=np.float32)
    assert [len(update(dets, t, None)) for t in (0.5, 0.6)][1] == 1  # type: ignore[arg-type]


def test_only_botsort_takes_the_camera() -> None:
    first = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
    moved = np.array([[300, 0, 310, 10, 0.9, 0]], dtype=np.float32)
    jump = np.array([[1, 0, 300], [0, 1, 0]], dtype=np.float32)
    botsort = REGISTRY.get("tracky-botsort").create(CONFIG)
    botsort(first, 0.5, None)
    tracks: Any = botsort(moved, 0.6, jump)
    assert tracks.ids.tolist() == [1]  # the pan keeps the id
    bytetrack = REGISTRY.get("tracky-bytetrack").create(CONFIG)
    bytetrack(first, 0.5, None)
    tracks = bytetrack(moved, 0.6, jump)
    assert tracks.ids.tolist() == []  # the camera is ignored, so a new tentative track
    tracks = bytetrack(moved, 0.7, jump)
    assert tracks.ids.tolist() == [2]


def test_long_names_stay_out_of_the_next_column(capsys: pytest.CaptureFixture[str]) -> None:
    args = ["run", "--adapter", "tracky-bytetrack", "--scene", "empty", "--repeats", "1"]
    assert main(args) == 0
    lines = capsys.readouterr().out.splitlines()
    header = next(line for line in lines if line.startswith("adapter"))
    row = next(line for line in lines if line.startswith("tracky-bytetrack"))
    assert row.split()[:2] == ["tracky-bytetrack", "empty"]
    assert header.index("scene") == row.index("empty")


def test_example_tracker_keeps_ids() -> None:
    tracker = GreedyIouTracker()
    dets = np.array([[0, 0, 10, 10, 1, 0], [50, 50, 60, 60, 1, 0]], dtype=np.float32)
    first = tracker.update(dets, 0.0)
    np.testing.assert_array_equal(tracker.update(dets[::-1].copy(), 0.1, None), first[::-1])
    assert tracker.update(np.empty((0, 6), dtype=np.float32), 0.2).shape == (0,)
    assert not set(tracker.update(dets, 5.0).tolist()) & set(first.tolist())


def test_input_copy_is_not_timed() -> None:
    clock = FakeClock()

    class CostlyCopy(np.ndarray):
        """An array whose copy takes time on the fake clock."""

        def copy(self, order: str = "C") -> NDArray[np.float32]:  # type: ignore[override]
            clock.now += 1_000_000
            return np.array(self, dtype=np.float32)

    scene = generate(CONFIG)
    frames = tuple(replace(f, dets=f.dets.view(CostlyCopy)) for f in scene.frames)
    adapter = FakeAdapter("a", clock, lambda i: 100)
    times = runner.time_scene(adapter, Scene(CONFIG, frames), warmup=0, clock=clock)
    assert clock.now >= 1_000_000 * len(frames)
    assert times == [100] * len(frames)


def test_adapter_gets_the_camera_read_only() -> None:
    clock = FakeClock()
    adapter = FakeAdapter("a", clock, lambda i: 100)
    scene = generate(replace(CONFIG, camera_motion=True))
    runner.time_scene(adapter, scene, warmup=0, clock=clock)
    assert adapter.cameras[0] is None
    for got, frame in zip(adapter.cameras[1:], scene.frames[1:], strict=True):
        assert got is not None
        assert frame.camera is not None
        assert not got.flags.writeable
        np.testing.assert_array_equal(got, frame.camera)


@pytest.mark.parametrize(("load", "busy"), [(0.2, False), (0.9, True), (None, False)])
def test_busy_machine_is_noted_but_still_compared(
    monkeypatch: pytest.MonkeyPatch, load: float | None, busy: bool
) -> None:
    monkeypatch.setattr(runner, "load_per_cpu", lambda: load)
    report = _report()
    assert report["load_per_cpu"] == {"start": load, "end": load}
    rows, notes = runner.compare(report, report)
    assert rows[0].verdict == "same"
    assert any("busy" in note for note in notes) is busy
