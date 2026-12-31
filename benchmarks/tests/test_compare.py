"""Tests for the reproducible multi-package benchmark (``benchmarks.compare``)."""

import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import tracky
from benchmarks import competitors
from benchmarks.compare import TRACKY_PRESETS, load_mot_sequence, main
from tracky.cache import CacheWriter

REPORT_COLUMNS = (
    "HOTA",
    "DetA",
    "AssA",
    "MOTA",
    "IDF1",
    "IDSW",
    "FPS",
    "median ms",
    "p99 ms",
)
JSON_COLUMNS = (
    "HOTA",
    "DetA",
    "AssA",
    "MOTA",
    "IDF1",
    "IDSW",
    "FPS",
    "median_ms",
    "p99_ms",
)


def make_mot_dataset(base: Path, seq_length: int = 6) -> Path:
    """Write a tiny MOTChallenge train folder with one moving pedestrian."""
    root = base / "data"
    sequence = root / "MOT17-01-SDP"
    (sequence / "gt").mkdir(parents=True)
    (sequence / "det").mkdir(parents=True)
    (sequence / "seqinfo.ini").write_text(
        "[Sequence]\n"
        "name=MOT17-01-SDP\n"
        "imDir=img1\n"
        "frameRate=10\n"
        f"seqLength={seq_length}\n"
        "imWidth=100\n"
        "imHeight=80\n"
        "imExt=.jpg\n"
    )
    gt_lines = []
    det_lines = []
    for frame in range(1, seq_length + 1):
        x = 10.0 + frame
        gt_lines.append(f"{frame},1,{x},20,20,40,1,1,1\n")
        det_lines.append(f"{frame},-1,{x},20,20,40,0.9,-1,-1,-1\n")
    (sequence / "gt" / "gt.txt").write_text("".join(gt_lines))
    (sequence / "det" / "det.txt").write_text("".join(det_lines))
    return root


def make_cache(path: Path, *, with_embeddings: bool = False) -> Path:
    """Write a six-frame SequenceCache with ground truth."""
    writer = CacheWriter(fps=10.0, image_size=(100.0, 80.0))
    for frame in range(1, 7):
        x = 10.0 + frame
        kwargs: dict[str, object] = {}
        if with_embeddings:
            kwargs["embeddings"] = np.eye(16, dtype=np.float32)[frame][None, :]
        writer.append(
            np.array([[x, 20.0, x + 20.0, 60.0, 0.9, 0.0]], dtype=np.float32),
            timestamp=(frame - 1) / 10.0,
            gt_ids=[1],
            gt_boxes=[[x, 20.0, x + 20.0, 60.0]],
            **kwargs,
        )
    writer.save(path)
    return path


def read_track_frames(output_dir: Path, tracker: str, sequence: str) -> list[int]:
    """The frame numbers written in one tracker's MOT result file."""
    path = output_dir / "tracks" / tracker / f"{sequence}.txt"
    return [int(line.split(",")[0]) for line in path.read_text().splitlines() if line]


def check_report_and_json(output_dir: Path, tracker: str) -> dict[str, Any]:
    """Assert the required report columns and metadata, and return the JSON."""
    report = (output_dir / "report.md").read_text()
    header = next(line for line in report.splitlines() if line.startswith("| Tracker |"))
    for column in REPORT_COLUMNS:
        assert column in header
    assert "Environment & provenance" in report
    assert "Dataset" in report
    assert "Split" in report
    assert "--half-val" in report
    assert "--mode" in report
    assert "Warm-up frames" in report
    assert "Timed frames" in report

    data: dict[str, Any] = json.loads((output_dir / "results.json").read_text())
    for column in JSON_COLUMNS:
        assert column in data["columns"]
    env = data["environment"]
    assert env["python"] == platform.python_version()
    assert env["numpy"] == np.__version__
    assert env["tracky_version"] == tracky.__version__
    assert "cpu" in env
    assert "os" in env
    assert "tracky_git_commit" in env
    for package in competitors.PACKAGE_NAMES:
        assert package in env["competitors"]
        assert "version" in env["competitors"][package]
        assert package in env["competitor_versions"]
    assert "dataset" in env
    assert "split" in env
    assert "half_val" in env
    assert "mode" in env
    assert "warmup" in env
    assert "timed_frames" in env

    rows = [row for row in data["results"] if row["tracker"] == tracker]
    assert len(rows) == 1
    row = rows[0]
    for column in JSON_COLUMNS:
        assert column in row
    assert row["package"]
    assert row["version"]
    assert row["per_sequence"]
    for sequence_name, sequence_row in row["per_sequence"].items():
        assert sequence_name
        for column in JSON_COLUMNS:
            assert column in sequence_row
    return data


@pytest.fixture
def mot_root(tmp_path: Path) -> Path:
    """A tiny MOT17-shaped dataset."""
    return make_mot_dataset(tmp_path)


def test_full_run_writes_report_json_and_mot_tracks(
    mot_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(competitors, "available_in_current", lambda package: False)
    output_dir = tmp_path / "out"
    code = main(
        [
            "--dataset",
            "mot17",
            "--root",
            str(mot_root),
            "--detector",
            "SDP",
            "--trackers",
            "tracky-tracky",
            "--warmup",
            "1",
            "--output-dir",
            str(output_dir),
        ]
    )
    assert code == 0
    data = check_report_and_json(output_dir, "tracky-tracky")
    assert data["dataset"] == "mot17"
    assert data["half_val"] is False
    assert data["mode"] == "boxes"
    assert data["warmup"] == 1
    assert data["timed_frames"] == 5
    assert data["settings"]["dataset"] == "mot17"
    assert data["settings"]["half_val"] is False
    assert data["settings"]["mode"] == "boxes"
    assert data["settings"]["warmup"] == 1
    assert data["settings"]["timed_frames"] == 5
    assert data["results"][0]["timed_frames"] == 5
    assert data["results"][0]["HOTA"] == pytest.approx(100.0 * 5 / 6)
    assert read_track_frames(output_dir, "tracky-tracky", "MOT17-01-SDP") == [2, 3, 4, 5, 6]
    assert "No competitor packages are installed" in (output_dir / "report.md").read_text()
    assert "--env boxmot=" in (output_dir / "report.md").read_text()
    assert "Environment & provenance" in capsys.readouterr().out


def test_half_val_uses_the_second_half(mot_root: Path, tmp_path: Path) -> None:
    sequence = load_mot_sequence(
        mot_root / "MOT17-01-SDP",
        dets_dir=None,
        images_dir=None,
        half_val=True,
        need_images=False,
    )
    assert sequence.frame_numbers == [4, 5, 6]
    assert len(sequence.detections) == 3
    assert sequence.detections[0][0, 0] == pytest.approx(14.0)

    output_dir = tmp_path / "out_half"
    code = main(
        [
            "--dataset",
            "mot17",
            "--root",
            str(mot_root),
            "--detector",
            "SDP",
            "--trackers",
            "tracky-tracky",
            "--half-val",
            "--warmup",
            "0",
            "--output-dir",
            str(output_dir),
        ]
    )
    assert code == 0
    data = check_report_and_json(output_dir, "tracky-tracky")
    assert data["settings"]["half_val"] is True
    assert data["settings"]["sequences"][0]["frames"] == 3
    assert data["settings"]["sequences"][0]["first_frame"] == 4
    assert data["settings"]["sequences"][0]["last_frame"] == 6
    assert data["timed_frames"] == 3
    assert read_track_frames(output_dir, "tracky-tracky", "MOT17-01-SDP") == [5, 6]
    assert "--half-val**: true" in (output_dir / "report.md").read_text()


def test_dets_dir_overrides_det_txt(mot_root: Path, tmp_path: Path) -> None:
    external = tmp_path / "external_dets"
    external.mkdir()
    (external / "MOT17-01-SDP.txt").write_text(
        "".join(f"{frame},-1,200,30,20,40,0.95,-1,-1,-1\n" for frame in range(1, 7))
    )
    sequence = load_mot_sequence(
        mot_root / "MOT17-01-SDP",
        dets_dir=external,
        images_dir=None,
        half_val=False,
        need_images=False,
    )
    np.testing.assert_allclose(
        sequence.detections[0][0],
        [200.0, 30.0, 220.0, 70.0, 0.95, 0.0],
        rtol=1e-6,
    )

    output_dir = tmp_path / "out_dets"
    code = main(
        [
            "--dataset",
            "mot17",
            "--root",
            str(mot_root),
            "--detector",
            "SDP",
            "--dets-dir",
            str(external),
            "--trackers",
            "tracky-tracky",
            "--warmup",
            "0",
            "--output-dir",
            str(output_dir),
        ]
    )
    assert code == 0
    first_row = (
        (output_dir / "tracks" / "tracky-tracky" / "MOT17-01-SDP.txt")
        .read_text()
        .splitlines()[0]
        .split(",")
    )
    assert float(first_row[2]) == pytest.approx(200.0, abs=1.0)
    assert float(first_row[3]) == pytest.approx(30.0, abs=1.0)


def test_sequence_cache_full_and_half(tmp_path: Path) -> None:
    cache_path = make_cache(tmp_path / "cached-seq.npz")
    output_dir = tmp_path / "out_cache"
    code = main(
        [
            "--cache",
            str(cache_path),
            "--trackers",
            "tracky-tracky",
            "--warmup",
            "1",
            "--output-dir",
            str(output_dir),
        ]
    )
    assert code == 0
    data = check_report_and_json(output_dir, "tracky-tracky")
    assert data["settings"]["dataset"] == "cache"
    assert data["settings"]["total_frames"] == 6
    assert data["results"][0]["HOTA"] == pytest.approx(100.0 * 5 / 6)
    assert read_track_frames(output_dir, "tracky-tracky", "cached-seq") == [2, 3, 4, 5, 6]

    half_dir = tmp_path / "out_cache_half"
    code = main(
        [
            "--cache",
            str(cache_path),
            "--trackers",
            "tracky-tracky",
            "--half-val",
            "--warmup",
            "0",
            "--output-dir",
            str(half_dir),
        ]
    )
    assert code == 0
    half_data = check_report_and_json(half_dir, "tracky-tracky")
    assert half_data["settings"]["half_val"] is True
    assert half_data["settings"]["sequences"][0]["frames"] == 3
    assert read_track_frames(half_dir, "tracky-tracky", "cached-seq") == [5, 6]


def test_cache_with_embeddings_runs_appearance_without_a_model(tmp_path: Path) -> None:
    cache_path = make_cache(tmp_path / "embedded.npz", with_embeddings=True)
    output_dir = tmp_path / "out_appearance"
    code = main(
        [
            "--cache",
            str(cache_path),
            "--mode",
            "appearance",
            "--trackers",
            "tracky-tracky",
            "--warmup",
            "0",
            "--output-dir",
            str(output_dir),
        ]
    )
    assert code == 0
    data = check_report_and_json(output_dir, "tracky-tracky")
    assert data["settings"]["mode"] == "appearance"
    assert data["results"][0]["HOTA"] == pytest.approx(100.0 * 5 / 6)


def test_zero_competitors_runs_all_eleven_tracky_presets(
    mot_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(competitors, "available_in_current", lambda package: False)
    output_dir = tmp_path / "out_all"
    code = main(
        [
            "--dataset",
            "mot17",
            "--root",
            str(mot_root),
            "--detector",
            "SDP",
            "--warmup",
            "1",
            "--output-dir",
            str(output_dir),
        ]
    )
    assert code == 0
    data: dict[str, Any] = json.loads((output_dir / "results.json").read_text())
    assert {row["tracker"] for row in data["results"]} == {
        f"tracky-{preset}" for preset in TRACKY_PRESETS
    }
    assert len(data["results"]) == 11
    report = (output_dir / "report.md").read_text()
    assert "No competitor packages are installed" in report
    assert "boxmot" not in {row["tracker"].split("-")[0] for row in data["results"]}


def test_appearance_and_selective_require_a_model_without_cached_embeddings(
    mot_root: Path, tmp_path: Path
) -> None:
    for mode in ("appearance", "selective"):
        with pytest.raises(SystemExit, match="--reid-model"):
            main(
                [
                    "--dataset",
                    "mot17",
                    "--root",
                    str(mot_root),
                    "--detector",
                    "SDP",
                    "--mode",
                    mode,
                    "--trackers",
                    "tracky-tracky",
                    "--output-dir",
                    str(tmp_path / f"out_{mode}"),
                ]
            )
