"""HOTA, CLEAR MOT and IDF1 through `tracky.eval`."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import tracky
from tracky import Tracks, _core
from tracky import eval as te


def axis_frame(ids: list[int], boxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(ids, dtype=np.int64),
        np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
    )


def oriented_frame(ids: list[int], boxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(ids, dtype=np.int64),
        np.asarray(boxes, dtype=np.float64).reshape(-1, 5),
    )


def close(actual: float, expected: float) -> None:
    assert actual == pytest.approx(expected, abs=1e-10)


def test_module_is_exported_and_evaluate_is_aliased() -> None:
    imported = tracky.eval
    assert imported is te
    assert tracky.evaluate is te.evaluate
    assert "eval" in tracky.__all__
    assert "evaluate" in tracky.__all__


def test_eval_result_fields_are_exact_and_immutable() -> None:
    names = [field.name for field in dataclasses.fields(te.EvalResult)]
    assert names == [
        "hota",
        "deta",
        "assa",
        "loca",
        "mota",
        "motp",
        "idf1",
        "idp",
        "idr",
        "idsw",
        "fp",
        "fn",
        "tp",
        "frag",
        "mt",
        "pt",
        "ml",
        "gt_dets",
        "pred_dets",
        "gt_ids",
        "pred_ids",
    ]
    result = te.EvalResult(
        hota=1.0,
        deta=1.0,
        assa=1.0,
        loca=1.0,
        mota=1.0,
        motp=1.0,
        idf1=1.0,
        idp=1.0,
        idr=1.0,
        idsw=0,
        fp=0,
        fn=0,
        tp=0,
        frag=0,
        mt=0,
        pt=0,
        ml=0,
        gt_dets=0,
        pred_dets=0,
        gt_ids=0,
        pred_ids=0,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.hota = 0.0


def test_perfect_tracking_with_raw_arrays() -> None:
    gt = [axis_frame([1, 2], [[0, 0, 10, 10], [20, 20, 40, 60]])] * 2
    pred = [axis_frame([1, 2], [[0, 0, 10, 10], [20, 20, 40, 60]])] * 2
    result = te.evaluate(gt, pred)
    assert result.hota == 1.0
    assert result.deta == 1.0
    assert result.assa == 1.0
    assert result.loca == 1.0
    assert result.mota == 1.0
    assert result.motp == 1.0
    assert result.idf1 == 1.0
    assert result.idp == 1.0
    assert result.idr == 1.0
    assert result.idsw == 0
    assert result.fp == 0
    assert result.fn == 0
    assert result.tp == 4
    assert result.frag == 0
    assert result.mt == 2
    assert result.pt == 0
    assert result.ml == 0
    assert result.gt_dets == 4
    assert result.pred_dets == 4
    assert result.gt_ids == 2
    assert result.pred_ids == 2
    for name in (
        "hota",
        "deta",
        "assa",
        "loca",
        "mota",
        "motp",
        "idf1",
        "idp",
        "idr",
    ):
        assert isinstance(getattr(result, name), float)
    for name in (
        "idsw",
        "fp",
        "fn",
        "tp",
        "frag",
        "mt",
        "pt",
        "ml",
        "gt_dets",
        "pred_dets",
        "gt_ids",
        "pred_ids",
    ):
        assert isinstance(getattr(result, name), int)


def test_accepts_lists_and_float_arrays() -> None:
    gt = [([1], [[0.0, 0.0, 10.0, 10.0]])]
    pred = [(np.array([1]), np.array([[0, 0, 10, 10]], dtype=np.float32))]
    result = te.evaluate(gt, pred)
    assert result.hota == 1.0
    assert result.tp == 1


def test_pred_can_be_tracks_objects() -> None:
    tracker = tracky.Tracker("bytetrack", fps=30, confirm_hits=1)
    dets = np.array([[10, 20, 30, 60, 0.9, 0], [100, 100, 120, 140, 0.9, 0]], dtype=np.float32)
    pred = [tracker.update(dets), tracker.update(dets)]
    assert all(isinstance(frame, Tracks) for frame in pred)
    gt = [(frame.ids, frame.boxes) for frame in pred]
    result = te.evaluate(gt, pred)
    assert result.hota == 1.0
    assert result.mota == 1.0
    assert result.idf1 == 1.0
    assert result.tp == 4


def test_one_id_switch() -> None:
    gt = [axis_frame([1], [[0, 0, 10, 10]]) for _ in range(4)]
    pred = [
        axis_frame([1], [[0, 0, 10, 10]]),
        axis_frame([1], [[0, 0, 10, 10]]),
        axis_frame([2], [[0, 0, 10, 10]]),
        axis_frame([2], [[0, 0, 10, 10]]),
    ]
    result = te.evaluate(gt, pred)
    assert result.idsw == 1
    assert result.tp == 4
    assert result.fp == 0
    assert result.fn == 0
    close(result.mota, 0.75)
    close(result.motp, 1.0)
    close(result.hota, math.sqrt(0.5))
    close(result.deta, 1.0)
    close(result.assa, 0.5)
    close(result.loca, 1.0)
    close(result.idf1, 0.5)
    assert result.mt == 1
    assert result.pred_ids == 2


def test_false_positives_false_negatives_and_empty_frames() -> None:
    gt = [
        axis_frame([1], [[0, 0, 10, 10]]),
        axis_frame([1, 2], [[0, 0, 10, 10], [50, 50, 60, 60]]),
        axis_frame([], []),
    ]
    pred = [
        axis_frame([1, 2], [[0, 0, 10, 10], [100, 100, 110, 110]]),
        axis_frame([1], [[0, 0, 10, 10]]),
        axis_frame([], []),
    ]
    result = te.evaluate(gt, pred)
    assert result.tp == 2
    assert result.fp == 1
    assert result.fn == 1
    assert result.idsw == 0
    close(result.mota, 1 / 3)
    close(result.hota, math.sqrt(0.5))
    close(result.deta, 0.5)
    close(result.assa, 1.0)
    close(result.idf1, 2 / 3)
    assert result.mt == 1
    assert result.pt == 0
    assert result.ml == 1


def test_empty_frames_do_not_change_metrics() -> None:
    gt = [axis_frame([1], [[0, 0, 10, 10]]), axis_frame([1], [[0, 0, 10, 10]])]
    pred = [axis_frame([1], [[0, 0, 10, 10]]), axis_frame([1], [[0, 0, 10, 10]])]
    with_gap_gt = [gt[0], axis_frame([], []), gt[1]]
    with_gap_pred = [pred[0], axis_frame([], []), pred[1]]
    assert te.evaluate(gt, pred) == te.evaluate(with_gap_gt, with_gap_pred)


def test_native_eval_accepts_fortran_negative_odd_and_zero_layouts() -> None:
    ids = np.array([1], dtype=np.int64)
    boxes = np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float64)
    expected = _core._eval([ids], [boxes], [ids], [boxes], "axis_aligned", 0.5)
    odd_ids = np.ndarray((1,), dtype=np.int64, buffer=bytearray(32), strides=(13,))
    odd_ids[:] = ids
    odd_boxes = np.ndarray(boxes.shape, dtype=np.float64, buffer=bytearray(64), strides=(27, 9))
    odd_boxes[:] = boxes
    misaligned_ids = np.ndarray((1,), dtype=np.int64, buffer=bytearray(ids.nbytes + 8), offset=1)
    misaligned_ids[:] = ids
    misaligned_boxes = np.ndarray(
        boxes.shape, dtype=np.float64, buffer=bytearray(boxes.nbytes + 8), offset=1
    )
    misaligned_boxes[:] = boxes
    reversed_ids = ids[::-1].copy()[::-1]
    reversed_boxes = boxes[::-1].copy()[::-1]
    assert not odd_boxes.flags.aligned
    assert not misaligned_boxes.flags.aligned
    assert not misaligned_ids.flags.aligned
    assert reversed_boxes.strides[0] < 0
    assert reversed_ids.strides[0] < 0
    for given_ids, given_boxes in [
        (np.asfortranarray(ids), np.asfortranarray(boxes)),
        (reversed_ids, reversed_boxes),
        (odd_ids, odd_boxes),
        (misaligned_ids, misaligned_boxes),
    ]:
        assert (
            _core._eval([given_ids], [given_boxes], [given_ids], [given_boxes], "axis_aligned", 0.5)
            == expected
        )
    empty_ids = np.zeros((0,), dtype=np.int64)
    empty_boxes = np.ndarray((0, 4), dtype=np.float64, buffer=bytearray(32), strides=(27, 9))
    empty = _core._eval([empty_ids], [empty_boxes], [empty_ids], [empty_boxes], "axis_aligned", 0.5)
    assert empty[1][0] == 0


def test_empty_sequence() -> None:
    result = te.evaluate([], [])
    assert result.hota == 0.0
    assert result.deta == 0.0
    assert result.assa == 0.0
    assert result.loca == 1.0
    assert result.mota == 0.0
    assert result.motp == 0.0
    assert result.idf1 == 0.0
    assert result.tp == 0
    assert result.fp == 0
    assert result.fn == 0
    assert result.gt_dets == 0
    assert result.pred_dets == 0


def test_empty_prediction() -> None:
    gt = [axis_frame([1], [[0, 0, 10, 10]]), axis_frame([1], [[0, 0, 10, 10]])]
    pred = [axis_frame([], []), axis_frame([], [])]
    result = te.evaluate(gt, pred)
    assert result.hota == 0.0
    assert result.mota == 0.0
    assert result.motp == 0.0
    assert result.idf1 == 0.0
    assert result.fp == 0
    assert result.fn == 2
    assert result.tp == 0
    assert result.ml == 1
    assert result.gt_dets == 2
    assert result.pred_dets == 0


def test_empty_ground_truth() -> None:
    gt = [axis_frame([], []), axis_frame([], [])]
    pred = [axis_frame([1], [[0, 0, 10, 10]]), axis_frame([1], [[0, 0, 10, 10]])]
    result = te.evaluate(gt, pred)
    assert result.hota == 0.0
    assert result.mota == 0.0
    assert result.idf1 == 0.0
    assert result.fp == 2
    assert result.fn == 0
    assert result.tp == 0
    assert result.mt == 0
    assert result.pt == 0
    assert result.ml == 0
    # The combined summary computes MOTA from the summed counts, like TrackEval.
    combined = te.evaluate_sequences([(gt, pred)])
    assert combined.mota == -2.0


def test_fragmented_track() -> None:
    gt = [axis_frame([1], [[0, 0, 10, 10]]) for _ in range(4)]
    pred = [
        axis_frame([1], [[0, 0, 10, 10]]),
        axis_frame([2], [[100, 100, 110, 110]]),
        axis_frame([1], [[0, 0, 10, 10]]),
        axis_frame([1], [[0, 0, 10, 10]]),
    ]
    result = te.evaluate(gt, pred)
    assert result.tp == 3
    assert result.fp == 1
    assert result.fn == 1
    assert result.idsw == 0
    assert result.frag == 1
    assert result.mt == 0
    assert result.pt == 1
    assert result.ml == 0
    close(result.mota, 0.5)


def test_mt_pt_ml() -> None:
    gt = []
    pred = []
    for frame in range(5):
        gt.append(
            axis_frame(
                [1, 2, 3],
                [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]],
            )
        )
        ids = [1]
        boxes = [[0, 0, 10, 10]]
        if frame in (0, 3):
            ids.append(2)
            boxes.append([20, 20, 30, 30])
        pred.append(axis_frame(ids, boxes))
    result = te.evaluate(gt, pred)
    assert result.mt == 1
    assert result.pt == 1
    assert result.ml == 1
    assert result.tp == 7
    assert result.fn == 8
    assert result.fp == 0
    assert result.frag == 1
    assert result.gt_ids == 3
    assert result.pred_ids == 2


def test_iou_threshold_boundary_and_validation() -> None:
    gt = [axis_frame([1], [[0, 0, 10, 10]])]
    pred = [axis_frame([1], [[0, 0, 10, 5]])]
    at_half = te.evaluate(gt, pred, iou_threshold=0.5)
    assert at_half.tp == 1
    close(at_half.motp, 0.5)
    above = te.evaluate(gt, pred, iou_threshold=0.500001)
    assert above.tp == 0
    assert above.fn == 1
    assert above.fp == 1
    assert above.idf1 == 0.0


def test_multiple_sequences_are_combined() -> None:
    gt1 = [axis_frame([1], [[0, 0, 10, 10]]), axis_frame([1], [[0, 0, 10, 10]])]
    pred1 = [axis_frame([1], [[0, 0, 10, 10]]), axis_frame([1], [[0, 0, 10, 10]])]
    gt2 = [axis_frame([1], [[0, 0, 10, 10]]) for _ in range(4)]
    pred2 = [
        axis_frame([1], [[0, 0, 10, 10]]),
        axis_frame([1], [[0, 0, 10, 10]]),
        axis_frame([2], [[0, 0, 10, 10]]),
        axis_frame([2], [[0, 0, 10, 10]]),
    ]
    combined = te.evaluate_sequences([(gt1, pred1), (gt2, pred2)])
    assert combined.gt_dets == 6
    assert combined.pred_dets == 6
    assert combined.gt_ids == 2
    assert combined.pred_ids == 3
    assert combined.tp == 6
    assert combined.fp == 0
    assert combined.fn == 0
    assert combined.idsw == 1
    assert combined.mt == 2
    close(combined.mota, 5 / 6)
    close(combined.deta, 1.0)
    close(combined.assa, 4 / 6)
    close(combined.hota, math.sqrt(2 / 3))
    close(combined.idf1, 4 / 6)


def test_evaluate_sequences_of_one_matches_evaluate_for_normal_sequence() -> None:
    gt = [axis_frame([1], [[0, 0, 10, 10]]), axis_frame([1], [[0, 0, 10, 10]])]
    pred = [axis_frame([1], [[0, 0, 10, 10]]), axis_frame([1], [[0, 0, 10, 5]])]
    assert te.evaluate(gt, pred) == te.evaluate_sequences([(gt, pred)])


def test_oriented_boxes_perfect_and_turns() -> None:
    gt = [
        oriented_frame([1, 2], [[100, 80, 40, 20, 0.3], [200, 150, 30, 60, -0.7]]) for _ in range(2)
    ]
    result = te.evaluate(gt, gt, geometry="oriented")
    assert result.hota == 1.0
    assert result.mota == 1.0
    assert result.motp == 1.0
    assert result.idf1 == 1.0
    assert result.tp == 4

    def turn_quarter(
        frames: list[tuple[np.ndarray, np.ndarray]],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for ids, boxes in frames:
            turned = boxes.copy()
            turned[:, [2, 3]] = boxes[:, [3, 2]]
            turned[:, 4] = boxes[:, 4] + math.pi / 2
            out.append((ids, turned))
        return out

    def turn_half(
        frames: list[tuple[np.ndarray, np.ndarray]],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for ids, boxes in frames:
            turned = boxes.copy()
            turned[:, 4] = boxes[:, 4] + math.pi
            out.append((ids, turned))
        return out

    for turned in (turn_quarter(gt), turn_half(gt)):
        other = te.evaluate(turned, turned, geometry="oriented")
        assert other.hota == pytest.approx(result.hota, abs=1e-6)
        assert other.mota == pytest.approx(result.mota, abs=1e-6)
        assert other.idf1 == pytest.approx(result.idf1, abs=1e-6)


def test_oriented_angle_zero_matches_axis_aligned() -> None:
    axis = te.evaluate(
        [axis_frame([1], [[80, 70, 120, 90]])],
        [axis_frame([1], [[80, 70, 120, 90]])],
    )
    oriented = te.evaluate(
        [oriented_frame([1], [[100, 80, 40, 20, 0.0]])],
        [oriented_frame([1], [[100, 80, 40, 20, 0.0]])],
        geometry="oriented",
    )
    assert oriented.hota == pytest.approx(axis.hota, abs=1e-6)
    assert oriented.mota == pytest.approx(axis.mota, abs=1e-6)
    assert oriented.idf1 == pytest.approx(axis.idf1, abs=1e-6)


def write_mot(path: Path, rows: list[str]) -> None:
    path.write_text("".join(f"{row}\n" for row in rows), encoding="utf-8")


def test_evaluate_mot_reads_files(tmp_path: Path) -> None:
    gt = tmp_path / "gt.txt"
    pred = tmp_path / "pred.txt"
    write_mot(gt, ["1,1,10,10,20,20,1,1,1", "2,1,12,10,20,20,1,1,1"])
    write_mot(pred, ["1,1,10,10,20,20,0.9,-1,-1", "2,1,12,10,20,20,0.9,-1,-1"])
    result = te.evaluate_mot(gt, pred)
    assert result.hota == 1.0
    assert result.mota == 1.0
    assert result.idf1 == 1.0
    assert result.gt_dets == 2
    assert result.pred_dets == 2


def test_evaluate_mot_keeps_large_ids_apart(tmp_path: Path) -> None:
    gt = tmp_path / "gt.txt"
    pred = tmp_path / "pred.txt"
    rows = [
        "1,9007199254740992,0,0,10,10",
        "1,9007199254740993,20,0,10,10",
    ]
    write_mot(gt, rows)
    write_mot(pred, rows)
    result = te.evaluate_mot(gt, pred)
    assert result.gt_ids == 2
    assert result.pred_ids == 2
    assert result.hota == 1.0


def test_evaluate_rejects_ids_outside_int64() -> None:
    good = [([1], [[0, 0, 10, 10]])]
    with pytest.raises(ValueError, match="ids must fit in int64"):
        te.evaluate([(np.array([float(2**63)]), np.zeros((1, 4)))], good)
    with pytest.raises(ValueError, match="ids must fit in int64"):
        te.evaluate([(np.array([2**64 - 1], dtype=np.uint64), np.zeros((1, 4)))], good)
    with pytest.raises(ValueError, match="ids must fit in int64"):
        te.evaluate([(np.array([float(-(2**63) - 2048)]), np.zeros((1, 4)))], good)


def test_evaluate_mot_accepts_result_style_columns_in_ground_truth(tmp_path: Path) -> None:
    gt = tmp_path / "gt.txt"
    pred = tmp_path / "pred.txt"
    write_mot(gt, ["1,1,10,10,20,20,1,-1,-1"])
    write_mot(pred, ["1,1,10,10,20,20,0.9,-1,-1"])
    result = te.evaluate_mot(gt, pred)
    assert result.hota == 1.0
    assert result.tp == 1


def test_evaluate_mot_filters_mot_ground_truth(tmp_path: Path) -> None:
    gt = tmp_path / "gt.txt"
    pred = tmp_path / "pred.txt"
    write_mot(
        gt,
        [
            "1,1,0,0,10,10,1,1,1",
            "1,2,50,50,10,10,1,2,1",
            "1,3,100,100,10,10,0,1,1",
        ],
    )
    write_mot(
        pred,
        [
            "1,1,0,0,10,10,0.9,-1,-1",
            "1,2,50,50,10,10,0.9,-1,-1",
            "1,3,100,100,10,10,0.9,-1,-1",
        ],
    )
    result = te.evaluate_mot(gt, pred)
    assert result.gt_dets == 1
    assert result.pred_dets == 2
    assert result.tp == 1
    assert result.fp == 1
    assert result.fn == 0


def test_evaluate_mot_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        te.evaluate_mot(tmp_path / "missing-gt.txt", tmp_path / "missing-pred.txt")


def test_evaluate_mot_malformed_file(tmp_path: Path) -> None:
    gt = tmp_path / "gt.txt"
    pred = tmp_path / "pred.txt"
    write_mot(gt, ["1,1,0,0,10,10"])
    write_mot(pred, ["1,1,0,0"])
    with pytest.raises(ValueError, match="line 1"):
        te.evaluate_mot(gt, pred)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"geometry": "rotated"}, "geometry must be 'axis_aligned' or 'oriented'"),
        ({"iou_threshold": -0.1}, "iou_threshold must be between 0 and 1"),
        ({"iou_threshold": 1.5}, "iou_threshold must be between 0 and 1"),
        ({"iou_threshold": float("nan")}, "iou_threshold must be between 0 and 1"),
        ({"iou_threshold": "0.5"}, "iou_threshold must be a number"),
    ],
)
def test_keyword_validation(kwargs: dict[str, Any], message: str) -> None:
    gt = [axis_frame([1], [[0, 0, 10, 10]])]
    with pytest.raises(ValueError, match=message):
        te.evaluate(gt, gt, **kwargs)


def test_evaluate_snapshots_reused_frame_buffers() -> None:
    def frames() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        ids = np.array([0], dtype=np.int64)
        box = np.empty((1, 4), dtype=np.float64)
        for index, x in enumerate((0.0, 100.0), start=1):
            ids[0] = index
            box[0] = [x, 0.0, x + 10.0, 10.0]
            yield ids, box

    expected = [
        (np.array([1], dtype=np.int64), np.array([[0.0, 0.0, 10.0, 10.0]])),
        (np.array([2], dtype=np.int64), np.array([[100.0, 0.0, 110.0, 10.0]])),
    ]
    result = te.evaluate(expected, frames())
    assert result == te.evaluate(expected, expected)


def test_evaluate_snapshots_reused_longlong_ids() -> None:
    def frames() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        ids = np.array([1], dtype=np.longlong)
        box = np.array([[0.0, 0.0, 10.0, 10.0]])
        for value in (1, 2):
            ids[0] = value
            yield ids, box

    expected = [
        (np.array([1], dtype=np.int64), np.array([[0.0, 0.0, 10.0, 10.0]])),
        (np.array([2], dtype=np.int64), np.array([[0.0, 0.0, 10.0, 10.0]])),
    ]
    assert te.evaluate(expected, frames()) == te.evaluate(expected, expected)


def test_evaluate_rejects_boxes_with_non_finite_geometry() -> None:
    frames = [([1], [[0.0, 0.0, 1e200, 1e200]])]
    with pytest.raises(ValueError, match="frame 0"):
        te.evaluate(frames, frames)
    with pytest.raises(ValueError, match="frame 0"):
        te.evaluate(
            [([1], [[0.0, 0.0, 1e200, 1e200, 0.0]])],
            [([1], [[0.0, 0.0, 1.0, 1.0, 0.0]])],
            geometry="oriented",
        )


def test_frame_validation_errors() -> None:
    good = [axis_frame([1], [[0, 0, 10, 10]])]
    with pytest.raises(ValueError, match="same number of frames"):
        te.evaluate(good, [])
    with pytest.raises(ValueError, match="must be an \\(ids, boxes\\) pair"):
        te.evaluate([([1],)], good)
    with pytest.raises(ValueError, match="ids must be 1D"):
        te.evaluate([(np.array([[1]]), np.zeros((1, 4)))], good)
    with pytest.raises(ValueError, match="ids must be whole numbers"):
        te.evaluate([(["a"], np.zeros((1, 4)))], good)
    with pytest.raises(ValueError, match="ids must be whole numbers"):
        te.evaluate([(np.array([1.5]), np.zeros((1, 4)))], good)
    with pytest.raises(ValueError, match="ids must be finite"):
        te.evaluate([(np.array([np.nan]), np.zeros((1, 4)))], good)
    with pytest.raises(ValueError, match="boxes must have shape \\[N, 4\\]"):
        te.evaluate([([1], np.zeros((1, 5)))], good)
    with pytest.raises(ValueError, match="boxes must have shape \\[N, 5\\]"):
        te.evaluate([([1], np.zeros((1, 4)))], good, geometry="oriented")
    with pytest.raises(ValueError, match="boxes must be finite"):
        te.evaluate([([1], np.array([[0, 0, np.nan, 10]]))], good)
    with pytest.raises(ValueError, match="x2 < x1"):
        te.evaluate([([1], np.array([[10, 0, 0, 10]]))], good)
    with pytest.raises(ValueError, match="negative width or height"):
        te.evaluate(
            [([1], np.array([[0, 0, -1, 10, 0.0]]))],
            [([1], np.array([[0, 0, 10, 10, 0.0]]))],
            geometry="oriented",
        )
    with pytest.raises(ValueError, match="ids and 1 boxes"):
        te.evaluate([([1, 2], np.zeros((1, 4)))], good)
    with pytest.raises(ValueError, match="duplicate id 1"):
        te.evaluate([([1, 1], np.array([[0, 0, 10, 10], [20, 0, 30, 10]]))], good)
    with pytest.raises(ValueError, match="must be a sequence of frames"):
        te.evaluate("not frames", good)


def test_evaluate_sequences_validation() -> None:
    good = [axis_frame([1], [[0, 0, 10, 10]])]
    with pytest.raises(ValueError, match="must be a \\(gt, pred\\) pair"):
        te.evaluate_sequences([(good,)])
    with pytest.raises(ValueError, match="sequences\\[0\\] gt and pred must have"):
        te.evaluate_sequences([(good, [])])
    empty = te.evaluate_sequences([])
    assert empty.hota == 0.0
    assert empty.loca == 1.0
