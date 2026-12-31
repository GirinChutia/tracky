"""The statistics and drawings behind the README benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pytest

from benchmarks import check_results, datasets, download, publish, render_figures

PUBLISHED = Path(__file__).resolve().parents[2] / "docs" / "benchmarks" / "results.json"


def _sequence(tp: float, fn: float, fp: float, assa: float) -> dict[str, list[float]]:
    return {
        "HOTA_TP": [tp] * 19,
        "HOTA_FN": [fn] * 19,
        "HOTA_FP": [fp] * 19,
        "AssA": [assa] * 19,
    }


def test_hota_combines_sequences_by_counts() -> None:
    sequences = {"a": _sequence(80, 10, 10, 0.5), "b": _sequence(20, 20, 0, 1.0)}
    counts = publish.sequence_counts(sequences, ["a", "b"])
    alone = publish.hota(counts, np.eye(2))
    both = publish.hota(counts, np.ones((1, 2)))
    assert alone == pytest.approx([100 * np.sqrt(0.8 * 0.5), 100 * np.sqrt(0.5 * 1.0)])
    # DetA = 100 / 140, AssA = (80 * 0.5 + 20 * 1.0) / 100
    assert both == pytest.approx([100 * np.sqrt(100 / 140 * 0.6)])


def test_difference_is_zero_against_itself() -> None:
    sequences = {"a": _sequence(80, 10, 10, 0.5), "b": _sequence(20, 20, 0, 1.0)}
    counts = publish.sequence_counts(sequences, ["a", "b"])
    found = publish.paired_difference(counts, counts)
    assert found == {"delta": 0.0, "ci95": [0.0, 0.0], "per_sequence": [0.0, 0.0]}


def test_frontier_keeps_only_unbeaten_trackers() -> None:
    trackers: dict[str, dict[str, Any]] = {
        "fast": {"median_us": 1, "HOTA": 50},
        "beaten": {"median_us": 3, "HOTA": 55},
        "best": {"median_us": 2, "HOTA": 60},
    }
    assert render_figures.frontier(trackers) == [(1.0, 50.0), (2.0, 60.0)]


def test_published_figure_matches_the_published_results() -> None:
    results = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    for name, theme in render_figures.THEMES.items():
        drawn = render_figures.accuracy_latency(results, theme)
        ElementTree.fromstring(drawn)
        asset = PUBLISHED.parents[1] / "assets" / f"accuracy-latency-{name}.svg"
        assert asset.read_text(encoding="utf-8") == drawn


def test_published_results_match_themselves() -> None:
    results = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    lines, matches = check_results.compare(results, results, 0.0)
    assert matches
    assert len(lines) == 5 * len(datasets.DATASETS)


def test_changed_accuracy_does_not_match() -> None:
    results = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    changed = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    changed["datasets"]["mot17"]["trackers"]["boxmot-botsort"]["HOTA"] -= 1.0
    lines, matches = check_results.compare(changed, results, 0.3)
    assert not matches
    assert "  largest HOTA change   -1.00 (boxmot-botsort)" in lines


def test_a_missing_tracker_does_not_match() -> None:
    results = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    changed = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    del changed["datasets"]["mot17"]["trackers"]["boxmot-botsort"]
    assert not check_results.compare(changed, results, 0.3)[1]


def test_macos_metadata_files_are_not_frames(tmp_path: Path) -> None:
    (tmp_path / "img1").mkdir()
    for name in ("000002.jpg", "000001.jpg", "._000001.jpg"):
        (tmp_path / "img1" / name).touch()
    assert [path.name for path in datasets.frame_paths(tmp_path)] == ["000001.jpg", "000002.jpg"]


def test_incomplete_downloads_are_reported(tmp_path: Path) -> None:
    mot17 = datasets.DATASETS["mot17"]
    assert download.check(mot17, tmp_path) == "0 of 7 videos"
    for index in range(7):
        folder = mot17.root(tmp_path) / f"video-{index}"
        (folder / "gt").mkdir(parents=True)
        (folder / "gt" / "gt.txt").touch()
        (folder / "img1").mkdir()
        (folder / "img1" / "000001.jpg").touch()
    assert download.check(mot17, tmp_path) == "7 of 2652 frames"


def test_published_results_hold_no_local_paths() -> None:
    content = PUBLISHED.read_text(encoding="utf-8")
    assert "/Users" not in content
    assert "/home" not in content
