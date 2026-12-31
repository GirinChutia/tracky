"""The camera accuracy benchmark, on a tiny made-up dataset and made-up images.

The images are made up and read through a fake reader, so Pillow is not needed.
"""

from pathlib import Path

import numpy as np
import pytest

from benchmarks.accuracy import CAMERA_TRACKERS
from benchmarks.camera_accuracy import run_sequence, track

RESULT_FOLDERS = {"botsort", *CAMERA_TRACKERS}


def textured(path: Path) -> np.ndarray:
    """The same made-up image for every frame, so the camera sees no motion."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (100, 200, 3), dtype=np.uint8)


def blank(path: Path) -> np.ndarray:
    """A plain grey image: the camera finds no corners and gives up."""
    return np.full((100, 200, 3), 128, dtype=np.uint8)


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Labels for two detectors of one sequence, and images for the SDP folder only."""
    data = tmp_path / "labels"
    for name in ("MOT17-02-SDP", "MOT17-02-FRCNN"):
        folder = data / name
        (folder / "det").mkdir(parents=True)
        (folder / "seqinfo.ini").write_text(
            "[Sequence]\nframeRate=10\nseqLength=3\nimWidth=200\nimHeight=100\n"
        )
        (folder / "det" / "det.txt").write_text(
            "1,-1,10,20,30,40,0.9,-1,-1,-1\n2,-1,10,20,30,40,0.9,-1,-1,-1\n"
        )
    images = tmp_path / "images"
    (images / "MOT17-02-SDP" / "img1").mkdir(parents=True)
    return images, data


def test_track_writes_every_result_folder_for_one_detector(
    dataset: tuple[Path, Path], tmp_path: Path
) -> None:
    images, data = dataset
    results = tmp_path / "results"
    summaries = track(data, images, results, "SDP", read=textured)
    assert {path.parent.name for path in results.rglob("*.txt")} == RESULT_FOLDERS
    assert all(path.name == "MOT17-02-SDP.txt" for path in results.rglob("*.txt"))
    assert len(summaries) == 1
    assert summaries[0].startswith("MOT17-02-SDP: camera gave up on 0 of 2 frames, median ")


def test_rows_follow_the_frames_and_the_track(dataset: tuple[Path, Path], tmp_path: Path) -> None:
    images, data = dataset
    results = tmp_path / "results"
    track(data, images, results, "SDP", read=textured)
    lines = (results / "botsort+camera" / "MOT17-02-SDP.txt").read_text().splitlines()
    # botsort waits for two matches before reporting a track, so frame 1 has no row.
    assert [line.split(",")[:2] for line in lines] == [["2", "1"]]
    assert lines[0].endswith(",1,-1,-1,-1")


def test_each_tracker_writes_its_own_rows(dataset: tuple[Path, Path], tmp_path: Path) -> None:
    """Every tracker writes one file for the sequence, the one without camera motion too."""
    images, data = dataset
    results = tmp_path / "results"
    track(data, images, results, "SDP", read=textured)
    without = (results / "botsort" / "MOT17-02-SDP.txt").read_text()
    assert without.count("\n") == 1
    assert (results / "ocsort+camera" / "MOT17-02-SDP.txt").exists()


def test_a_blank_background_counts_as_given_up(dataset: tuple[Path, Path]) -> None:
    images, data = dataset
    rows, summary = run_sequence(data / "MOT17-02-SDP", images, read=blank)
    assert summary.startswith("MOT17-02-SDP: camera gave up on 2 of 2 frames, median ")
    assert set(rows) == RESULT_FOLDERS


def test_both_detectors_read_the_sdp_frames(dataset: tuple[Path, Path]) -> None:
    images, data = dataset
    read: list[str] = []

    def recording(path: Path) -> np.ndarray:
        read.append(path.relative_to(images).as_posix())
        return textured(path)

    run_sequence(data / "MOT17-02-FRCNN", images, read=recording)
    assert read[0] == "MOT17-02-SDP/img1/000001.jpg"
    assert len(read) == 3
