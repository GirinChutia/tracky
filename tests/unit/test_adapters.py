"""Detector adapters: supported results, errors, conversion and update_from."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest

import tracky
from tracky import Tracker
from tracky.adapters import detections


class FakeTensor:
    """Tensor stand-in whose direct NumPy conversion raises."""

    def __init__(self, values: object) -> None:
        """Wrap ``values``."""
        self.values = np.asarray(values)
        self.calls: list[str] = []

    def __array__(self, *args: object, **kwargs: object) -> None:
        """Refuse direct conversion."""
        raise AssertionError("convert through detach, cpu and float")

    def detach(self) -> FakeTensor:
        """Return a detached stand-in."""
        self.calls.append("detach")
        return self

    def cpu(self) -> FakeTensor:
        """Return a CPU stand-in."""
        self.calls.append("cpu")
        return self

    def float(self) -> SimpleNamespace:
        """Return the float32 values as a NumPy namespace."""
        self.calls.append("float")
        values = self.values.astype(np.float32)
        return SimpleNamespace(numpy=lambda: values)


class FakeBoxes:
    """Stands in for Ultralytics' Boxes object."""

    def __init__(self, xyxy: object, conf: object, cls: object) -> None:
        """Hold the boxes, scores and classes."""
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    @property
    def data(self) -> object:
        """Fail if read."""
        raise AssertionError("the adapter must not read .data")


class FakeOBB:
    """Stands in for Ultralytics' OBB object."""

    def __init__(self, xywhr: object, conf: object, cls: object) -> None:
        """Hold the rotated boxes, scores and classes."""
        self.xywhr = xywhr
        self.conf = conf
        self.cls = cls

    @property
    def data(self) -> object:
        """Fail if read."""
        raise AssertionError("the adapter must not read .data")


class FakeResult:
    """Stands in for an Ultralytics Results object."""

    def __init__(self, boxes: object = None, obb: object = None) -> None:
        """Hold the boxes or rotated boxes."""
        self.boxes = boxes
        self.obb = obb


class FakeDetections:
    """Stands in for a supervision Detections object."""

    def __init__(
        self,
        xyxy: object = None,
        confidence: object = None,
        class_id: object = None,
        data: object = None,
    ) -> None:
        """Hold axis-aligned or rotated detections."""
        if xyxy is not None:
            self.xyxy = xyxy
        self.confidence = confidence
        self.class_id = class_id
        if data is not None:
            self.data = data


def tracky_corners(cx: float, cy: float, w: float, h: float, angle: float) -> np.ndarray:
    """Rebuild the four corners in tracky's convention."""
    cos, sin = math.cos(angle), math.sin(angle)
    u = np.array([cos, -sin]) * (w / 2)
    v = np.array([sin, cos]) * (h / 2)
    centre = np.array([cx, cy])
    return np.array([centre - u - v, centre + u - v, centre + u + v, centre - u + v])


def ultralytics_corners(cx: float, cy: float, w: float, h: float, angle: float) -> np.ndarray:
    """Rebuild the four corners in Ultralytics' clockwise convention."""
    cos, sin = math.cos(angle), math.sin(angle)
    u = np.array([cos, sin]) * (w / 2)
    v = np.array([-sin, cos]) * (h / 2)
    centre = np.array([cx, cy])
    return np.array([centre - u - v, centre + u - v, centre + u + v, centre - u + v])


def assert_same_corners(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.shape == expected.shape == (4, 2)
    for point in actual:
        assert np.min(np.linalg.norm(expected - point, axis=1)) < 1e-4
    for point in expected:
        assert np.min(np.linalg.norm(actual - point, axis=1)) < 1e-4


def assert_tracks_equal(first: tracky.Tracks, second: tracky.Tracks) -> None:
    for name in (
        "ids",
        "boxes",
        "scores",
        "class_ids",
        "det_index",
        "states",
        "age_s",
        "unseen_s",
    ):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name), err_msg=name)


def test_ultralytics_boxes_preserve_order_and_values() -> None:
    xyxy = np.array(
        [
            [301, 60, 361, 200],
            [-50, -10, 20, 40],
            [100, 50, 90, 130],
        ],
        dtype=np.float64,
    )
    conf = np.array([0.8, 0.4, 0.9])
    cls = np.array([2, 0, 5])
    result = FakeResult(boxes=FakeBoxes(xyxy, conf, cls))

    out = detections(result)

    expected = np.column_stack([xyxy, conf, cls]).astype(np.float32)
    np.testing.assert_array_equal(out, expected)
    assert out.dtype == np.float32
    assert out.flags.c_contiguous
    assert not np.shares_memory(out, xyxy)


def test_ultralytics_half_precision_and_tensors() -> None:
    boxes = FakeTensor(np.array([[10, 20, 30, 40]], dtype=np.float16))
    conf = FakeTensor(np.array([0.75], dtype=np.float16))
    cls = FakeTensor(np.array([3], dtype=np.float16))
    result = FakeResult(boxes=FakeBoxes(boxes, conf, cls))

    out = detections(result)

    np.testing.assert_allclose(out, [[10, 20, 30, 40, 0.75, 3]])
    assert out.dtype == np.float32
    assert boxes.calls == ["detach", "cpu", "float"]
    assert conf.calls == ["detach", "cpu", "float"]
    assert cls.calls == ["detach", "cpu", "float"]


def test_supervision_boxes_and_missing_class_id() -> None:
    xyxy = np.array([[10, 20, 30, 40], [50, 60, 70, 80]], dtype=np.float32)
    confidence = np.array([0.9, 0.4], dtype=np.float32)
    result = FakeDetections(xyxy=xyxy, confidence=confidence, class_id=None)

    out = detections(result)

    np.testing.assert_allclose(out, [[10, 20, 30, 40, 0.9, 0], [50, 60, 70, 80, 0.4, 0]])
    assert out.shape == (2, 6)


def test_supervision_missing_confidence_says_scores_are_needed() -> None:
    result = FakeDetections(
        xyxy=np.array([[10, 20, 30, 40]], dtype=np.float32),
        confidence=None,
        class_id=np.array([1]),
    )
    with pytest.raises(ValueError, match="scores are needed"):
        detections(result)
    rotated = FakeDetections(
        confidence=None,
        class_id=np.array([1]),
        data={"xyxyxyxy": tracky_corners(10, 20, 30, 10, 0.2)[None, :, :]},
    )
    with pytest.raises(ValueError, match="scores are needed"):
        detections(rotated, geometry="oriented")


@pytest.mark.parametrize("angle", [-1.4, -0.5, 0.0, 0.4, 1.3, 1.9, 2.7])
def test_supervision_corners_rebuild_to_the_same_points(angle: float) -> None:
    expected = tracky_corners(120.0, 80.0, 40.0, 20.0, angle)
    result = FakeDetections(
        confidence=np.array([0.8], dtype=np.float32),
        class_id=np.array([2]),
        data={"xyxyxyxy": expected[None, :, :]},
    )

    out = detections(result, geometry="oriented")

    assert out.shape == (1, 7)
    cx, cy, w, h, got_angle = out[0, :5]
    rebuilt = tracky_corners(float(cx), float(cy), float(w), float(h), float(got_angle))
    assert_same_corners(rebuilt, expected)


@pytest.mark.parametrize("angle", [-2.0, -0.6, 0.0, 0.5, 1.3, 2.2, 3.0])
def test_ultralytics_obb_angles_match_rebuilt_corners(angle: float) -> None:
    expected = ultralytics_corners(150.0, 90.0, 50.0, 20.0, angle)
    boxes = FakeOBB(
        xywhr=np.array([[150.0, 90.0, 50.0, 20.0, angle]], dtype=np.float32),
        conf=np.array([0.9], dtype=np.float32),
        cls=np.array([1]),
    )
    result = FakeResult(boxes=None, obb=boxes)

    out = detections(result, geometry="oriented")

    assert out.shape == (1, 7)
    cx, cy, w, h, got_angle = out[0, :5]
    rebuilt = tracky_corners(float(cx), float(cy), float(w), float(h), float(got_angle))
    assert_same_corners(rebuilt, expected)


def test_mapping_with_tensors() -> None:
    boxes = FakeTensor(np.array([[10, 20, 30, 40]], dtype=np.float32))
    scores = FakeTensor(np.array([0.7], dtype=np.float32))
    labels = FakeTensor(np.array([4], dtype=np.float32))
    result = {"boxes": boxes, "scores": scores, "labels": labels}

    out = detections(result)

    np.testing.assert_allclose(out, [[10, 20, 30, 40, 0.7, 4]])
    assert boxes.calls == ["detach", "cpu", "float"]
    assert scores.calls == ["detach", "cpu", "float"]
    assert labels.calls == ["detach", "cpu", "float"]


def test_supervision_corners_accept_tensors() -> None:
    corners = FakeTensor(tracky_corners(50.0, 60.0, 30.0, 10.0, -0.3)[None, :, :])
    confidence = FakeTensor(np.array([0.8], dtype=np.float32))
    class_id = FakeTensor(np.array([1], dtype=np.float32))
    result = FakeDetections(confidence=confidence, class_id=class_id, data={"xyxyxyxy": corners})

    out = detections(result, geometry="oriented")

    assert out.shape == (1, 7)
    assert corners.calls == ["detach", "cpu", "float"]


def test_list_and_tuple_unwrap_one_result() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            np.array([[10, 20, 30, 40]], dtype=np.float32),
            np.array([0.9], dtype=np.float32),
            np.array([1]),
        )
    )
    direct = detections(result)
    np.testing.assert_array_equal(detections([result]), direct)
    np.testing.assert_array_equal(detections((result,)), direct)


def test_several_results_raise_call_once_per_frame() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            np.array([[10, 20, 30, 40]], dtype=np.float32),
            np.array([0.9], dtype=np.float32),
            np.array([1]),
        )
    )
    with pytest.raises(ValueError, match="once per frame"):
        detections([result, result])
    with pytest.raises(ValueError, match="once per frame"):
        detections((result, result))


def test_empty_list_or_tuple_explains_one_result_per_frame() -> None:
    for empty in ([], ()):
        with pytest.raises(ValueError, match="one result per frame") as error:
            detections(empty)
        assert "(empty) result" in str(error.value)


def test_unsupported_type_names_type_and_supported_results() -> None:
    with pytest.raises(TypeError) as error:
        detections(42)
    message = str(error.value)
    assert "int" in message
    for word in ("Ultralytics", "supervision", "torchvision", "Hugging Face", "list", "tuple"):
        assert word in message


def test_rotated_results_need_oriented_geometry() -> None:
    obb_result = FakeResult(
        obb=FakeOBB(
            np.array([[10, 20, 30, 40, 0.2]], dtype=np.float32),
            np.array([0.9], dtype=np.float32),
            np.array([1]),
        )
    )
    with pytest.raises(ValueError, match=r'geometry="oriented"'):
        detections(obb_result)
    corners_result = FakeDetections(
        confidence=np.array([0.8], dtype=np.float32),
        class_id=np.array([1]),
        data={"xyxyxyxy": tracky_corners(10, 20, 30, 10, 0.2)[None, :, :]},
    )
    with pytest.raises(ValueError, match=r'geometry="oriented"'):
        detections(corners_result)


def test_plain_results_need_axis_aligned_geometry() -> None:
    result = FakeResult(
        boxes=FakeBoxes(
            np.array([[10, 20, 30, 40]], dtype=np.float32),
            np.array([0.9], dtype=np.float32),
            np.array([1]),
        )
    )
    with pytest.raises(ValueError, match="axis-aligned"):
        detections(result, geometry="oriented")
    supervision = FakeDetections(
        xyxy=np.array([[10, 20, 30, 40]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([1]),
    )
    with pytest.raises(ValueError, match="axis-aligned"):
        detections(supervision, geometry="oriented")
    mapping = {
        "boxes": np.array([[10, 20, 30, 40]], dtype=np.float32),
        "scores": np.array([0.9], dtype=np.float32),
        "labels": np.array([1]),
    }
    with pytest.raises(ValueError, match="axis-aligned"):
        detections(mapping, geometry="oriented")


@pytest.mark.parametrize("geometry", ["axis_aligned", "oriented"])
def test_empty_results_give_empty_arrays(
    geometry: Literal["axis_aligned", "oriented"],
) -> None:
    results = [
        FakeResult(
            boxes=FakeBoxes(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,)),
            )
        ),
        FakeResult(
            obb=FakeOBB(
                np.zeros((0, 5), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,)),
            )
        ),
        FakeDetections(
            xyxy=np.zeros((0, 4), dtype=np.float32),
            confidence=np.zeros((0,), dtype=np.float32),
            class_id=None,
        ),
        FakeDetections(
            xyxy=np.zeros((0, 4), dtype=np.float32),
            confidence=None,
            class_id=None,
        ),
        FakeDetections(
            confidence=np.zeros((0,), dtype=np.float32),
            class_id=None,
            data={"xyxyxyxy": np.zeros((0, 4, 2), dtype=np.float32)},
        ),
        {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.int64),
        },
    ]
    width = 7 if geometry == "oriented" else 6
    for result in results:
        out = detections(result, geometry=geometry)
        assert out.shape == (0, width)
        assert out.dtype == np.float32
        assert out.flags.c_contiguous


def test_class_id_at_limit_is_allowed_and_above_raises() -> None:
    boxes = np.array([[10, 20, 30, 40]], dtype=np.float32)
    result = FakeResult(
        boxes=FakeBoxes(
            boxes,
            np.array([0.9], dtype=np.float32),
            np.array([2**24], dtype=np.int64),
        )
    )
    out = detections(result)
    assert out[0, 5] == float(2**24)

    for bad_class in (np.array([2**24 + 1], dtype=np.int64), np.array([2**24 + 1.0])):
        bad = FakeResult(boxes=FakeBoxes(boxes, np.array([0.9], dtype=np.float32), bad_class))
        with pytest.raises(ValueError, match=r"2\*\*24"):
            detections(bad)


@pytest.mark.parametrize("geometry", ["axis_aligned", "oriented"])
def test_update_from_matches_update_over_frames(
    geometry: Literal["axis_aligned", "oriented"],
) -> None:
    if geometry == "axis_aligned":
        frames = [
            np.array([[100, 50, 140, 130, 0.9, 0], [300, 60, 360, 200, 0.8, 2]], dtype=np.float32),
            np.array(
                [[105, 52, 145, 132, 0.85, 0], [90, 200, 130, 280, 0.7, 1]],
                dtype=np.float32,
            ),
            np.zeros((0, 6), dtype=np.float32),
            np.array([[110, 54, 150, 134, 0.9, 0], [305, 62, 365, 202, 0.8, 2]], dtype=np.float32),
        ]
        results: list[Any] = [
            {
                "boxes": frame[:, :4],
                "scores": frame[:, 4],
                "labels": frame[:, 5].astype(np.int64),
            }
            for frame in frames
        ]
    else:
        frames = [
            np.array(
                [[100, 80, 40, 20, 0.3, 0.9, 0], [250, 120, 60, 30, -0.5, 0.8, 1]],
                dtype=np.float32,
            ),
            np.array(
                [[102, 81, 40, 20, 0.35, 0.85, 0], [248, 121, 60, 30, -0.45, 0.75, 1]],
                dtype=np.float32,
            ),
            np.zeros((0, 7), dtype=np.float32),
            np.array(
                [[104, 82, 40, 20, 0.4, 0.9, 0], [245, 122, 60, 30, -0.4, 0.8, 1]],
                dtype=np.float32,
            ),
        ]
        results = []
        for frame in frames:
            xywhr = frame[:, :5].copy()
            xywhr[:, 4] = -xywhr[:, 4]
            results.append(
                FakeResult(
                    obb=FakeOBB(
                        xywhr,
                        frame[:, 5],
                        frame[:, 6],
                    )
                )
            )
    direct = Tracker("bytetrack", fps=30, geometry=geometry)
    adapted = Tracker("bytetrack", fps=30, geometry=geometry)
    for frame, result in zip(frames, results, strict=True):
        assert_tracks_equal(direct.update(frame), adapted.update_from(result))


def test_update_from_oriented_accepts_empty_supervision_between_frames() -> None:
    def obb_result(cx: float) -> FakeResult:
        return FakeResult(
            obb=FakeOBB(
                np.array([[cx, 80, 40, 20, 0.3]], dtype=np.float32),
                np.array([0.9], dtype=np.float32),
                np.array([0]),
            )
        )

    empty = FakeDetections(
        xyxy=np.zeros((0, 4), dtype=np.float32),
        confidence=np.zeros((0,), dtype=np.float32),
        class_id=np.zeros((0,), dtype=np.float32),
    )
    tracker = Tracker("bytetrack", fps=30, geometry="oriented", confirm_hits=1)
    first = tracker.update_from(obb_result(100.0))
    middle = tracker.update_from(empty)
    last = tracker.update_from(obb_result(101.0))
    assert first.ids.tolist() == [1]
    assert len(middle) == 0
    assert last.ids.tolist() == [1]


def test_update_from_forwards_timestamp_camera_and_embeddings() -> None:
    frame = np.array([[100, 50, 140, 130, 0.9, 0], [300, 60, 360, 200, 0.8, 2]], dtype=np.float32)
    result = {
        "boxes": frame[:, :4],
        "scores": frame[:, 4],
        "labels": frame[:, 5].astype(np.int64),
    }
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    camera = [[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]]
    direct = Tracker("botsort", appearance=True, confirm_hits=1)
    adapted = Tracker("botsort", appearance=True, confirm_hits=1)
    for time in (1.0, 1.1):
        first = direct.update(frame, timestamp=time, camera=camera, embeddings=embeddings)
        second = adapted.update_from(result, timestamp=time, camera=camera, embeddings=embeddings)
        assert_tracks_equal(first, second)


def test_update_from_forwards_image_and_embedder() -> None:
    frame = np.array([[100, 50, 140, 130, 0.9, 0]], dtype=np.float32)
    result = {"boxes": frame[:, :4], "scores": frame[:, 4], "labels": np.array([0])}
    image = np.zeros((120, 160, 3), dtype=np.uint8)

    def embedder(_image: object, boxes: np.ndarray) -> np.ndarray:
        return np.ones((len(boxes), 3), dtype=np.float32)

    direct = Tracker("tracky", fps=30, reid=True)
    adapted = Tracker("tracky", fps=30, reid=True)
    for _ in range(2):
        first = direct.update(frame, image=image, embedder=embedder)
        second = adapted.update_from(result, image=image, embedder=embedder)
        assert_tracks_equal(first, second)
    assert adapted.stats.embedder_calls == direct.stats.embedder_calls


def test_update_from_error_leaves_tracker_unchanged() -> None:
    tracker = Tracker("bytetrack", fps=30)
    with pytest.raises(TypeError, match="int"):
        tracker.update_from(42)
    assert tracker.stats.frames == 0
