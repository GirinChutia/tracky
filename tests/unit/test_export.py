"""Exporting tracks to CSV, MOT and COCO files."""

from __future__ import annotations

import csv
import json
import math
import os
import stat
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import tracky
from tracky.export import TrackWriter
from tracky.tracks import Tracks


def make_tracks(
    rows: list[list[float]],
    *,
    oriented: bool = False,
    ids: list[int] | None = None,
    classes: list[int] | None = None,
    scores: list[float] | None = None,
    states: list[int] | None = None,
) -> Tracks:
    columns = 5 if oriented else 4
    array = np.asarray(rows, dtype=np.float32)
    if array.size == 0:
        array = np.empty((0, columns), dtype=np.float32)
    count = len(array)
    track_ids = (
        np.arange(1, count + 1, dtype=np.int64) if ids is None else np.asarray(ids, dtype=np.int64)
    )
    class_ids = (
        np.zeros(count, dtype=np.int32) if classes is None else np.asarray(classes, dtype=np.int32)
    )
    track_scores = (
        np.ones(count, dtype=np.float32) if scores is None else np.asarray(scores, dtype=np.float32)
    )
    track_states = (
        np.ones(count, dtype=np.uint8) if states is None else np.asarray(states, dtype=np.uint8)
    )
    return Tracks(
        (
            track_ids,
            array,
            track_scores,
            class_ids,
            np.zeros(count, dtype=np.int32),
            track_states,
            np.zeros(count, dtype=np.float32),
            np.zeros(count, dtype=np.float32),
        )
    )


def empty_tracks(oriented: bool = False) -> Tracks:
    return make_tracks([], oriented=oriented)


def read_csv(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def read_coco(path: Path) -> dict[str, Any]:
    def reject(token: str) -> None:
        raise AssertionError(f"invalid JSON constant {token}")

    text = path.read_text(encoding="utf-8")
    return json.loads(text, parse_constant=reject)


def input_box_angle_corners(box: list[float]) -> list[tuple[float, float]]:
    cx, cy, width, height, angle = (float(value) for value in box)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    ux, uy = cos_a, -sin_a
    vx, vy = sin_a, cos_a
    return [
        (
            cx + sx * width / 2 * ux + sy * height / 2 * vx,
            cy + sx * width / 2 * uy + sy * height / 2 * vy,
        )
        for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))
    ]


def test_module_is_exported() -> None:
    assert tracky.export.TrackWriter is TrackWriter
    assert "export" in tracky.__all__
    assert tracky.export.__all__ == ["TrackWriter"]


def test_format_is_picked_from_suffix_or_given_explicitly(tmp_path: Path) -> None:
    for suffix in (".csv", ".txt", ".json"):
        path = tmp_path / f"tracks{suffix}"
        kwargs: dict[str, Any] = {"image_size": (100, 80)} if suffix == ".json" else {}
        with TrackWriter(path, **kwargs) as writer:
            writer.append(make_tracks([[1, 2, 3, 4]]))
        assert path.exists()
    explicit = tmp_path / "tracks.data"
    with TrackWriter(explicit, format="csv") as writer:
        writer.append(make_tracks([[1, 2, 3, 4]]))
    assert explicit.read_text(encoding="utf-8").startswith("frame,time_s")


@pytest.mark.parametrize("suffix", [".xml", ".mp4", ""])
def test_unknown_suffix_lists_the_three_formats(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"tracks{suffix}"
    with pytest.raises(ValueError, match="format") as caught:
        TrackWriter(path)
    message = str(caught.value)
    assert "csv" in message
    assert "mot" in message
    assert "coco" in message
    assert not path.exists()


def test_suffix_is_case_insensitive(tmp_path: Path) -> None:
    path = tmp_path / "tracks.CSV"
    with TrackWriter(path) as writer:
        writer.append(make_tracks([[1, 2, 3, 4]]))
    assert path.read_text(encoding="utf-8").startswith("frame,time_s")


@pytest.mark.parametrize("value", ["xml", "CSV", "", 1, True])
def test_bad_format_lists_the_three_formats(tmp_path: Path, value: object) -> None:
    with pytest.raises(ValueError, match="format") as caught:
        TrackWriter(tmp_path / "tracks.csv", format=value)  # type: ignore[arg-type]
    message = str(caught.value)
    assert "csv" in message
    assert "mot" in message
    assert "coco" in message


def test_constructor_arguments_are_checked(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="path"):
        TrackWriter(12)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="path"):
        TrackWriter("")
    with pytest.raises(ValueError, match="names"):
        TrackWriter(tmp_path / "a.csv", names={-1: "person"})
    with pytest.raises(ValueError, match="names"):
        TrackWriter(tmp_path / "a.csv", names={True: "person"})
    with pytest.raises(ValueError, match="names"):
        TrackWriter(tmp_path / "a.csv", names={0: 1})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="names"):
        TrackWriter(tmp_path / "a.csv", names=["ok", 1])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="names"):
        TrackWriter(tmp_path / "a.csv", names="no")
    with pytest.raises(ValueError, match="image_size"):
        TrackWriter(tmp_path / "a.csv", image_size=(0, 10))
    with pytest.raises(ValueError, match="image_size"):
        TrackWriter(tmp_path / "a.csv", image_size=(10, -1))
    with pytest.raises(ValueError, match="image_size"):
        TrackWriter(tmp_path / "a.csv", image_size=(math.nan, 10))
    with pytest.raises(ValueError, match="image_size"):
        TrackWriter(tmp_path / "a.csv", image_size=(True, 10))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="image_size"):
        TrackWriter(tmp_path / "a.csv", image_size=(10, 10, 10))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="image_size is required"):
        TrackWriter(tmp_path / "a.json")
    with pytest.raises(ValueError, match="video"):
        TrackWriter(tmp_path / "a.json", image_size=(10, 10), video=12)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="video"):
        TrackWriter(
            tmp_path / "a.json",
            image_size=(10, 10),
            video={"id": 1.5},
        )
    with pytest.raises(ValueError, match="video"):
        TrackWriter(
            tmp_path / "a.json",
            image_size=(10, 10),
            video={"score": math.nan},
        )
    with pytest.raises(ValueError, match="overwrite"):
        TrackWriter(tmp_path / "a.csv", overwrite=1)  # type: ignore[arg-type]
    folder = tmp_path / "folder"
    folder.mkdir()
    with pytest.raises(IsADirectoryError):
        TrackWriter(folder, format="csv")
    with pytest.raises(FileNotFoundError):
        TrackWriter(tmp_path / "missing" / "a.csv")


def test_existing_path_needs_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "tracks.csv"
    path.write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        TrackWriter(path)
    assert path.read_text(encoding="utf-8") == "old"
    writer = TrackWriter(path, overwrite=True)
    writer.append(make_tracks([[1, 2, 3, 4]]))
    assert path.read_text(encoding="utf-8") == "old"
    writer.close()
    assert path.read_text(encoding="utf-8").startswith("frame,time_s")
    assert not list(tmp_path.glob(".*.tmp"))


def test_temporary_file_discard_exception_and_close(tmp_path: Path) -> None:
    path = tmp_path / "tracks.csv"
    writer = TrackWriter(path)
    assert not path.exists()
    assert len(list(tmp_path.glob(".tracks.csv.*.tmp"))) == 1
    writer.append(make_tracks([[1, 2, 3, 4]]))
    writer.discard()
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []

    def fail_inside_block() -> None:
        with TrackWriter(path) as writer:
            writer.append(make_tracks([[1, 2, 3, 4]]))
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        fail_inside_block()
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []

    with TrackWriter(path) as writer:
        writer.append(make_tracks([[1, 2, 3, 4]]))
    assert path.exists()
    writer.close()
    writer.discard()
    assert path.exists()

    with pytest.raises(ValueError, match="closed"):
        writer.append(make_tracks([[1, 2, 3, 4]]))

    other = tmp_path / "other.csv"
    writer = TrackWriter(other)
    writer.discard()
    writer.discard()
    assert not other.exists()

    existing = tmp_path / "keep.csv"
    existing.write_text("keep", encoding="utf-8")
    writer = TrackWriter(existing, overwrite=True)
    writer.append(make_tracks([[1, 2, 3, 4]]))
    writer.discard()
    assert existing.read_text(encoding="utf-8") == "keep"
    assert not list(tmp_path.glob(".*.tmp"))


def test_refused_append_changes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "tracks.csv"
    writer = TrackWriter(path, names={0: "person"})
    writer.append(make_tracks([[1, 2, 3, 4]]), time=0.0)
    refused = [
        (make_tracks([[5, 6, 7, 8]]), 0.0),
        (make_tracks([[5, 6, 7, 8]]), None),
        (make_tracks([[5, 6, 7, 8]], scores=[math.nan]), 1.0),
        (make_tracks([[7, 6, 5, 4]]), 1.0),
        (make_tracks([[5, 6, 7, 8]], states=[9]), 1.0),
        (make_tracks([[5, 6, 7, 8]], classes=[0], ids=[2, 2]), 1.0),
        (make_tracks([[5, 6, 7, 8, 0.1]], oriented=True), 1.0),
        (object(), 1.0),
    ]
    for tracks, time in refused:
        with pytest.raises(ValueError, match="frame 2"):
            writer.append(tracks, time=time)
    writer.append(make_tracks([[5, 6, 7, 8]], classes=[1]), time=1.0)
    writer.close()
    rows = read_csv(path)
    assert [row[0] for row in rows[1:]] == ["1", "2"]
    assert [row[1] for row in rows[1:]] == ["0.0", "1.0"]
    assert rows[-1][6:10] == ["5.0", "6.0", "7.0", "8.0"]


def test_errors_name_the_frame_number(tmp_path: Path) -> None:
    for suffix in (".csv", ".txt", ".json"):
        kwargs: dict[str, Any] = {"image_size": (100, 80)} if suffix == ".json" else {}
        path = tmp_path / f"tracks{suffix}"
        writer = TrackWriter(path, **kwargs)
        writer.append(make_tracks([[1, 2, 3, 4]]), time=0.0)
        with pytest.raises(ValueError, match="frame 2"):
            writer.append(make_tracks([[1, 2, 3, 4]]), time=-1.0)
        with pytest.raises(ValueError, match="frame 2"):
            writer.append(make_tracks([[1, 2, 3, 4]]), time=None)
        with pytest.raises(ValueError, match="frame 2"):
            writer.append(make_tracks([[1, 2, 3, 4]], scores=[math.inf]), time=1.0)
        with pytest.raises(ValueError, match="frame 2"):
            writer.append(make_tracks([[np.nan, 2, 3, 4]]), time=1.0)
        with pytest.raises(ValueError, match="frame 2"):
            writer.append(make_tracks([[1, 2, 3, 4, 0.1]], oriented=True), time=1.0)
        writer.discard()


def test_csv_axis_aligned_rows_names_time_and_states(tmp_path: Path) -> None:
    path = tmp_path / "tracks.csv"
    names = {
        0: "person",
        1: 'a,b"c\nd',
        2: "=SUM(A1)",
        3: "+cmd",
        4: "-x",
        5: "@x",
        6: "\tx",
        7: "\rx",
        8: "plain café",
    }
    first = make_tracks(
        [[10.1, 20.2, 50.5, 80.8], [1, 2, 3, 4]],
        ids=[1, 2],
        classes=[0, 7],
        scores=[0.9, 0.5],
        states=[2, 0],
    )
    with TrackWriter(path, names=names) as writer:
        writer.append(first, time=0.0)
        writer.append(empty_tracks(), time=0.1)
        writer.append(make_tracks([[5, 6, 7, 8]], ids=[3], classes=[1], scores=[0.25]), time=0.2)
        writer.append(make_tracks([[9, 10, 11, 12]], ids=[4], classes=[9]), time=0.3)
    text = path.read_text(encoding="utf-8")
    assert "\r\n" not in text
    rows = read_csv(path)
    assert rows[0] == [
        "frame",
        "time_s",
        "track_id",
        "class_id",
        "class_name",
        "score",
        "x1",
        "y1",
        "x2",
        "y2",
        "state",
    ]
    assert [row[0] for row in rows[1:]] == ["1", "1", "3", "4"]
    assert [row[1] for row in rows[1:]] == ["0.0", "0.0", "0.2", "0.3"]
    assert [row[2] for row in rows[1:]] == ["1", "2", "3", "4"]
    assert [row[4] for row in rows[1:]] == [
        "person",
        "'\rx",
        'a,b"c\nd',
        "",
    ]
    assert [row[10] for row in rows[1:]] == ["lost", "tentative", "confirmed", "confirmed"]
    assert rows[1][5] == "0.9"
    assert rows[1][6:10] == ["10.1", "20.2", "50.5", "80.8"]
    assert rows[3][6:10] == ["5.0", "6.0", "7.0", "8.0"]
    assert rows[4][5] == "1.0"
    assert rows[4][6:10] == ["9.0", "10.0", "11.0", "12.0"]
    assert read_csv(path) == rows

    for index, expected in enumerate(
        [
            "'=SUM(A1)",
            "'+cmd",
            "'-x",
            "'@x",
            "'\tx",
            "'\rx",
        ],
        start=2,
    ):
        special = tmp_path / f"special{index}.csv"
        with TrackWriter(special, names={0: names[index]}) as writer:
            writer.append(make_tracks([[0, 0, 1, 1]]))
        assert read_csv(special)[1][4] == expected


def test_csv_without_time_leaves_time_empty(tmp_path: Path) -> None:
    path = tmp_path / "tracks.csv"
    with TrackWriter(path, names=["person"]) as writer:
        writer.append(make_tracks([[1, 2, 3, 4]]))
        writer.append(empty_tracks())
        writer.append(make_tracks([[5, 6, 7, 8]], classes=[1]))
    rows = read_csv(path)
    assert all(row[1] == "" for row in rows[1:])
    assert [row[4] for row in rows[1:]] == ["person", ""]


def test_csv_rotated_header_and_values(tmp_path: Path) -> None:
    path = tmp_path / "tracks.csv"
    box = [100.25, 80.5, 40.125, 20.5, 0.3]
    with TrackWriter(path, names={0: "car"}) as writer:
        writer.append(make_tracks([box], oriented=True), time=0.5)
        writer.append(empty_tracks(oriented=True), time=0.6)
    rows = read_csv(path)
    assert rows[0] == [
        "frame",
        "time_s",
        "track_id",
        "class_id",
        "class_name",
        "score",
        "cx",
        "cy",
        "w",
        "h",
        "angle",
        "state",
    ]
    assert len(rows) == 2
    assert rows[1][0] == "1"
    assert rows[1][1] == "0.5"
    assert rows[1][4] == "car"
    assert [np.float32(float(value)).tobytes() for value in rows[1][6:11]] == [
        np.float32(value).tobytes() for value in box
    ]


def test_csv_never_uses_scientific_notation(tmp_path: Path) -> None:
    path = tmp_path / "tracks.csv"
    box = [0.00001, 100000000.0, 100000001.0, 200000000.0]
    with TrackWriter(path) as writer:
        writer.append(make_tracks([box], scores=[0.00001]))
    text = path.read_text(encoding="utf-8")
    rows = read_csv(path)
    numeric = [*rows[1][5:10], rows[1][1]]
    assert all("e" not in cell.lower() for cell in numeric)
    assert "0.00001" in text
    assert "100000000" in text
    assert "200000000" in text


def test_csv_float32_exactness_with_hypothesis(tmp_path: Path) -> None:
    @given(
        x1=st.floats(width=32, allow_nan=False, allow_infinity=False),
        y1=st.floats(width=32, allow_nan=False, allow_infinity=False),
        width=st.floats(width=32, allow_nan=False, allow_infinity=False),
        height=st.floats(width=32, allow_nan=False, allow_infinity=False),
        score=st.floats(width=32, min_value=0.0, max_value=1.0, allow_nan=False),
    )
    @settings(max_examples=100)
    def check(x1: float, y1: float, width: float, height: float, score: float) -> None:
        with np.errstate(over="ignore", invalid="ignore"):
            x2 = np.float32(x1) + np.float32(abs(width))
            y2 = np.float32(y1) + np.float32(abs(height))
        if not (np.isfinite(x2) and np.isfinite(y2)):
            return
        box = [np.float32(x1), np.float32(y1), x2, y2]
        path = tmp_path / "tracks.csv"
        with TrackWriter(path, overwrite=True) as writer:
            writer.append(make_tracks([box], scores=[score]))
        row = read_csv(path)[1]
        parsed = [np.float32(float(value)) for value in row[6:10]]
        assert [value.tobytes() for value in parsed] == [value.tobytes() for value in box]
        assert np.float32(float(row[5])).tobytes() == np.float32(score).tobytes()
        assert all("e" not in cell.lower() for cell in [*row[5:10], row[1]])

    check()


def test_mot_rows_and_format(tmp_path: Path) -> None:
    path = tmp_path / "tracks.txt"
    first = make_tracks(
        [[10.1, 20.2, 50.5, 80.8], [1, 2, 3, 4]],
        ids=[7, 8],
        states=[2, 0],
        scores=[0.9, 0.25],
    )
    with TrackWriter(path, names={0: "ignored"}) as writer:
        writer.append(first, time=0.0)
        writer.append(empty_tracks(), time=0.1)
        writer.append(make_tracks([[5, 6, 7, 8]], ids=[9], scores=[1.0]), time=0.2)
    text = path.read_text(encoding="utf-8")
    assert "frame" not in text
    lines = text.splitlines()
    assert len(lines) == 3
    fields = lines[0].split(",")
    assert len(fields) == 10
    assert fields[0] == "1"
    assert fields[1] == "7"
    assert [np.float32(float(value)) for value in fields[2:6]] == [
        np.float32(value)
        for value in [
            np.float32(10.1),
            np.float32(20.2),
            np.float32(50.5) - np.float32(10.1),
            np.float32(80.8) - np.float32(20.2),
        ]
    ]
    assert fields[6] == "0.9"
    assert fields[7:] == ["-1", "-1", "-1"]
    assert lines[1].split(",")[:4] == ["1", "8", "1.0", "2.0"]
    assert lines[2].split(",")[0:2] == ["3", "9"]
    assert "e" not in "".join(lines).lower()


def test_mot_rotated_boxes_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "tracks.txt"
    writer = TrackWriter(path)
    with pytest.raises(ValueError, match="frame 1") as caught:
        writer.append(make_tracks([[10, 20, 30, 40, 0.2]], oriented=True))
    assert "rotated" in str(caught.value)
    assert "axis-aligned" in str(caught.value)
    writer.append(make_tracks([[1, 2, 3, 4]]))
    writer.close()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_mot_reads_back_through_evaluate_mot_with_perfect_scores(tmp_path: Path) -> None:
    path = tmp_path / "tracks.txt"
    with TrackWriter(path) as writer:
        writer.append(make_tracks([[10, 20, 30, 50], [100, 100, 140, 160]], ids=[1, 2]))
        writer.append(empty_tracks())
        writer.append(make_tracks([[12, 22, 32, 52], [101, 101, 141, 161]], ids=[1, 2]))
    result = tracky.eval.evaluate_mot(path, path)
    assert result.hota == pytest.approx(1.0)
    assert result.mota == pytest.approx(1.0)
    assert result.idf1 == pytest.approx(1.0)
    assert result.tp == 4
    assert result.fp == 0
    assert result.fn == 0
    assert result.idsw == 0


def test_mot_float32_exactness_with_hypothesis(tmp_path: Path) -> None:
    @given(
        x1=st.floats(width=32, min_value=-1e10, max_value=1e10, allow_nan=False),
        y1=st.floats(width=32, min_value=-1e10, max_value=1e10, allow_nan=False),
        width=st.floats(width=32, min_value=0.0, max_value=1e10, allow_nan=False),
        height=st.floats(width=32, min_value=0.0, max_value=1e10, allow_nan=False),
        score=st.floats(width=32, min_value=0.0, max_value=1.0, allow_nan=False),
    )
    @settings(max_examples=80)
    def check(x1: float, y1: float, width: float, height: float, score: float) -> None:
        x2 = np.float32(x1) + np.float32(width)
        y2 = np.float32(y1) + np.float32(height)
        if not (np.isfinite(x2) and np.isfinite(y2)):
            return
        box = [np.float32(x1), np.float32(y1), x2, y2]
        target = tmp_path / "one.txt"
        with TrackWriter(target, overwrite=True) as writer:
            writer.append(make_tracks([box], scores=[score]))
        fields = target.read_text(encoding="utf-8").strip().split(",")
        parsed_box = [np.float32(float(value)) for value in fields[2:6]]
        expected = [
            np.float32(x1),
            np.float32(y1),
            np.float32(x2) - np.float32(x1),
            np.float32(y2) - np.float32(y1),
        ]
        assert [value.tobytes() for value in parsed_box] == [value.tobytes() for value in expected]
        assert np.float32(float(fields[6])).tobytes() == np.float32(score).tobytes()
        assert "e" not in target.read_text(encoding="utf-8").lower()

    check()


def test_coco_structure_images_annotations_categories_and_video(tmp_path: Path) -> None:
    path = tmp_path / "tracks.json"
    names = {0: "person", 4: "unused"}
    with TrackWriter(
        path,
        names=names,
        image_size=(640, 480),
        video="clip.mp4",
    ) as writer:
        writer.append(
            make_tracks(
                [[10.1, 20.2, 50.5, 80.8], [1, 2, 3, 4]],
                ids=[5, 6],
                classes=[0, 7],
                scores=[0.9, 0.25],
                states=[2, 0],
            ),
            time=0.0,
        )
        writer.append(empty_tracks(), time=0.1)
        writer.append(make_tracks([[5, 6, 7, 8]], ids=[5], classes=[2]), time=0.2)
    data = read_coco(path)
    assert set(data) == {"videos", "images", "annotations", "categories"}
    assert data["videos"] == [{"id": 1, "name": "clip.mp4"}]
    assert data["images"] == [
        {
            "id": 1,
            "video_id": 1,
            "frame_id": 1,
            "file_name": "000001.jpg",
            "width": 640,
            "height": 480,
            "time_s": 0.0,
        },
        {
            "id": 2,
            "video_id": 1,
            "frame_id": 2,
            "file_name": "000002.jpg",
            "width": 640,
            "height": 480,
            "time_s": 0.1,
        },
        {
            "id": 3,
            "video_id": 1,
            "frame_id": 3,
            "file_name": "000003.jpg",
            "width": 640,
            "height": 480,
            "time_s": 0.2,
        },
    ]
    assert len(data["annotations"]) == 3
    first = data["annotations"][0]
    assert set(first) == {
        "id",
        "image_id",
        "video_id",
        "category_id",
        "track_id",
        "bbox",
        "area",
        "score",
        "iscrowd",
    }
    assert first["id"] == 1
    assert first["image_id"] == 1
    assert first["video_id"] == 1
    assert first["category_id"] == 0
    assert first["track_id"] == 5
    assert first["score"] == pytest.approx(0.9)
    assert first["iscrowd"] == 0
    assert first["bbox"] == pytest.approx([10.1, 20.2, 40.4, 60.6])
    width = np.float32(50.5) - np.float32(10.1)
    height = np.float32(80.8) - np.float32(20.2)
    assert first["area"] == pytest.approx(float(width * height))
    assert [item["id"] for item in data["annotations"]] == [1, 2, 3]
    assert [item["image_id"] for item in data["annotations"]] == [1, 1, 3]
    assert data["annotations"][2]["category_id"] == 2
    assert {item["id"]: item["name"] for item in data["categories"]} == {
        0: "person",
        2: "class 2",
        4: "unused",
        7: "class 7",
    }


def test_coco_video_mapping_and_no_time_or_empty_video(tmp_path: Path) -> None:
    path = tmp_path / "empty.json"
    with TrackWriter(path, image_size=(320, 240), video={"name": "cat.mp4", "fps": 30}) as writer:
        writer.append(empty_tracks())
        writer.append(empty_tracks())
    data = read_coco(path)
    assert data["videos"] == [{"name": "cat.mp4", "fps": 30, "id": 1}]
    assert len(data["images"]) == 2
    assert all("time_s" not in image for image in data["images"])
    assert data["annotations"] == []
    assert data["categories"] == []

    empty = tmp_path / "zero.json"
    with TrackWriter(empty, image_size=(10, 20), video={"id": 7}) as writer:
        writer.append(empty_tracks(), time=1.0)
    data = read_coco(empty)
    assert data["videos"] == [{"id": 7}]
    assert data["images"][0]["video_id"] == 7
    assert data["images"][0]["time_s"] == 1.0
    assert data["annotations"] == []

    with TrackWriter(tmp_path / "none.json", image_size=(10, 20)) as writer:
        pass
    data = read_coco(tmp_path / "none.json")
    assert data["videos"] == [{"id": 1}]
    assert data["images"] == []
    assert data["annotations"] == []


def test_coco_rotated_bbox_area_and_corners(tmp_path: Path) -> None:
    path = tmp_path / "rotated.json"
    boxes = [
        [100.0, 80.0, 40.0, 20.0, 0.0],
        [100.0, 80.0, 40.0, 20.0, math.pi / 2],
        [100.0, 80.0, 40.0, 20.0, 0.3],
    ]
    with TrackWriter(path, names=["car"], image_size=(200, 150)) as writer:
        writer.append(make_tracks(boxes, oriented=True, ids=[1, 2, 3], classes=[0, 0, 0]), time=0.0)
        writer.append(empty_tracks(oriented=True), time=0.1)
    data = read_coco(path)
    assert len(data["annotations"]) == 3
    for annotation, box in zip(data["annotations"], boxes, strict=True):
        assert annotation["area"] == pytest.approx(
            np.float32(box[2]) * np.float32(box[3]), rel=1e-6
        )
        corners = input_box_angle_corners(box)
        xs = [point[0] for point in corners]
        ys = [point[1] for point in corners]
        assert annotation["bbox"] == pytest.approx(
            [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)], rel=1e-5, abs=1e-4
        )
        segmentation = annotation["segmentation"]
        assert len(segmentation) == 1
        polygon = segmentation[0]
        assert len(polygon) == 8
        parsed = np.asarray(polygon).reshape(4, 2)
        assert np.allclose(parsed, np.asarray(corners), rtol=1e-5, atol=1e-4)
    first = data["annotations"][0]
    assert first["bbox"] == pytest.approx([80.0, 70.0, 40.0, 20.0])
    assert first["segmentation"][0] == pytest.approx(
        [120.0, 90.0, 80.0, 90.0, 80.0, 70.0, 120.0, 70.0]
    )
    second = data["annotations"][1]
    assert second["bbox"] == pytest.approx([90.0, 60.0, 20.0, 40.0], abs=1e-5)


def test_coco_float32_exactness_with_hypothesis(tmp_path: Path) -> None:
    @given(
        x1=st.floats(width=32, min_value=-1e8, max_value=1e8, allow_nan=False),
        y1=st.floats(width=32, min_value=-1e8, max_value=1e8, allow_nan=False),
        width=st.floats(width=32, min_value=0.0, max_value=1e8, allow_nan=False),
        height=st.floats(width=32, min_value=0.0, max_value=1e8, allow_nan=False),
        score=st.floats(width=32, min_value=0.0, max_value=1.0, allow_nan=False),
    )
    @settings(max_examples=80)
    def check(x1: float, y1: float, width: float, height: float, score: float) -> None:
        x2 = np.float32(x1) + np.float32(width)
        y2 = np.float32(y1) + np.float32(height)
        if not (np.isfinite(x2) and np.isfinite(y2)):
            return
        box = [np.float32(x1), np.float32(y1), x2, y2]
        target = tmp_path / "one.json"
        with TrackWriter(target, image_size=(100, 100), overwrite=True, names=["thing"]) as writer:
            writer.append(make_tracks([box], scores=[score]))
        data = read_coco(target)
        annotation = data["annotations"][0]
        bbox = annotation["bbox"]
        assert np.float32(bbox[0]).tobytes() == np.float32(x1).tobytes()
        assert np.float32(bbox[1]).tobytes() == np.float32(y1).tobytes()
        expected_width = np.float32(x2) - np.float32(x1)
        expected_height = np.float32(y2) - np.float32(y1)
        assert np.float32(bbox[2]).tobytes() == expected_width.tobytes()
        assert np.float32(bbox[3]).tobytes() == expected_height.tobytes()
        expected_area = expected_width * expected_height
        assert np.float32(annotation["area"]).tobytes() == expected_area.tobytes()
        assert np.float32(annotation["score"]).tobytes() == np.float32(score).tobytes()

    check()


def test_all_formats_include_lost_and_tentative_tracks(tmp_path: Path) -> None:
    tracks = make_tracks(
        [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
        ids=[1, 2, 3],
        classes=[0, 0, 0],
        states=[0, 1, 2],
    )
    csv_path = tmp_path / "t.csv"
    cob_path = tmp_path / "t.json"
    mot_path = tmp_path / "t.txt"
    with TrackWriter(csv_path, names=["person"]) as writer:
        writer.append(tracks)
    with TrackWriter(cob_path, names=["person"], image_size=(20, 20)) as writer:
        writer.append(tracks)
    with TrackWriter(mot_path) as writer:
        writer.append(tracks)
    assert [row[10] for row in read_csv(csv_path)[1:]] == [
        "tentative",
        "confirmed",
        "lost",
    ]
    assert [row["track_id"] for row in read_coco(cob_path)["annotations"]] == [1, 2, 3]
    assert len(mot_path.read_text(encoding="utf-8").splitlines()) == 3


def test_empty_videos_and_empty_frames(tmp_path: Path) -> None:
    csv_path = tmp_path / "empty.csv"
    with TrackWriter(csv_path) as writer:
        pass
    assert read_csv(csv_path) == [
        [
            "frame",
            "time_s",
            "track_id",
            "class_id",
            "class_name",
            "score",
            "x1",
            "y1",
            "x2",
            "y2",
            "state",
        ]
    ]
    mot_path = tmp_path / "empty.txt"
    with TrackWriter(mot_path) as writer:
        pass
    assert mot_path.read_text(encoding="utf-8") == ""
    coco_path = tmp_path / "empty.json"
    with TrackWriter(coco_path, image_size=(30, 20), names=["person"]) as writer:
        pass
    data = read_coco(coco_path)
    assert data["images"] == []
    assert data["annotations"] == []
    assert data["categories"] == [{"id": 0, "name": "person"}]

    with TrackWriter(csv_path, overwrite=True) as writer:
        writer.append(empty_tracks(), time=0.0)
        writer.append(empty_tracks(), time=0.1)
    rows = read_csv(csv_path)
    assert len(rows) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="umask is POSIX")
def test_exports_get_normal_and_overwritten_permissions(tmp_path: Path) -> None:
    path = tmp_path / "tracks.csv"
    previous = os.umask(0o022)
    try:
        with TrackWriter(path) as writer:
            writer.append(make_tracks([[1, 2, 3, 4]]))
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == 0o644

    path.chmod(0o640)
    previous = os.umask(0o022)
    try:
        with TrackWriter(path, overwrite=True) as writer:
            writer.append(make_tracks([[1, 2, 3, 4]]))
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_coco_memory_stays_compact(tmp_path: Path) -> None:
    resource = pytest.importorskip("resource")
    path = tmp_path / "many.json"
    boxes = [[float(i), float(i + 1), float(i + 20), float(i + 30)] for i in range(20)]
    tracks = make_tracks(boxes)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    writer = TrackWriter(path, image_size=(100, 100))
    for index in range(100_000):
        writer.append(tracks, time=index / 30)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    writer.discard()
    scale = 1 if sys.platform == "darwin" else 1024
    assert (after - before) * scale < 300 * 1024 * 1024
