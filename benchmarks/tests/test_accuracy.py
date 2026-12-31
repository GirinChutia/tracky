"""The tracking step of the accuracy benchmark, on a tiny made-up dataset."""

from pathlib import Path

import pytest

from benchmarks.accuracy import main, sequences


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Two frames of one object in two sequences, with a missed third frame."""
    for name in ("A-X", "A-Y"):
        folder = tmp_path / "data" / name
        (folder / "det").mkdir(parents=True)
        (folder / "seqinfo.ini").write_text(
            "[Sequence]\nframeRate=10\nseqLength=3\nimWidth=200\nimHeight=100\n"
        )
        (folder / "det" / "det.txt").write_text(
            "1,-1,10,20,30,40,0.9,-1,-1,-1\n2,-1,10,20,30,40,0.9,-1,-1,-1\n"
        )
    return tmp_path / "data"


def test_track_writes_motchallenge_rows(dataset: Path, tmp_path: Path) -> None:
    results = tmp_path / "results"
    args = ["track", str(dataset), str(results), "--detector", "X", "--tracker", "bytetrack"]
    assert main(args) == 0
    files = [path.relative_to(results).as_posix() for path in results.rglob("*.txt")]
    assert files == ["bytetrack/A-X.txt"]
    row = "1,10.00,20.00,30.00,40.00,1,-1,-1,-1"
    # bytetrack waits for two matches before reporting a track, so frame 1 has no row.
    assert (results / files[0]).read_text() == f"2,{row}\n"


def test_sequences(dataset: Path) -> None:
    assert [path.name for path in sequences(dataset, None)] == ["A-X", "A-Y"]
    with pytest.raises(SystemExit, match="no sequences for detector 'Z'"):
        sequences(dataset, "Z")


def test_camera_trackers_are_scored_but_not_tracked(dataset: Path, tmp_path: Path) -> None:
    from benchmarks.accuracy import parser  # noqa: PLC0415

    args = parser().parse_args(["score", str(dataset), "results", "--tracker", "botsort+camera"])
    assert args.tracker == ["botsort+camera"]
    with pytest.raises(SystemExit):
        main(["track", str(dataset), str(tmp_path / "r"), "--tracker", "ocsort+camera"])
