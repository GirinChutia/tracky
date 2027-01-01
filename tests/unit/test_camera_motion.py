"""``CameraMotion``: input checks, accuracy on synthetic motion, and the pure steps.

The synthetic frames are warped by a bilinear warp written here. The texture has a
1/f amplitude spectrum, as photographs do, so its corners spread over the scales that
the pyramid uses.
"""

# Test helpers pass values of many types through.
# ruff: noqa: ANN401

import threading
import time
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from reference.camera import corner_score, least_squares, pyramid_level, shrink
from tracky import CameraMotion, _core

Array = npt.NDArray[Any]
Canvas = tuple[npt.NDArray[np.float32], int]

ACCURACY_PX = 0.5
TARGET_SHARE = 0.95
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
# The testing functions exist only in a build with the `testing` feature.
hooks: Any = _core


def natural(seed: int, height: int, width: int) -> Array:
    """Random three-channel ``uint8`` texture with a 1/f amplitude spectrum."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    # The lowest frequency is capped, so the amplitude stays finite at zero.
    amplitude = 1.0 / np.maximum(np.hypot(fx, fy), 1.0 / max(height, width))
    out = np.empty((height, width, 3))
    for channel in range(3):
        spectrum = amplitude * (
            rng.standard_normal((height, width)) + 1j * rng.standard_normal((height, width))
        )
        out[..., channel] = np.fft.ifft2(spectrum).real
    out = (out - out.mean()) / out.std()
    return np.clip(np.rint(128 + 45 * out), 0, 255).astype(np.uint8)


@cache
def canvas(height: int, width: int) -> Canvas:
    """A texture larger than the frame, by a margin on every side.

    The margin is an eighth of the width, which covers the largest shift, zoom and turn
    used here, so that a warp never samples past the edge.
    """
    margin = width // 8
    image = natural(7, height + 2 * margin, width + 2 * margin).astype(np.float32)
    return image, margin


def bilinear(image: npt.NDArray[np.float32], x: Array, y: Array) -> Array:
    """The image sampled bilinearly at the positions ``x, y``, which have the same shape."""
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    top = (1 - fx) * image[y0, x0] + fx * image[y0, x0 + 1]
    bottom = (1 - fx) * image[y0 + 1, x0] + fx * image[y0 + 1, x0 + 1]
    return (1 - fy) * top + fy * bottom


def warp(source: Canvas, matrix: Array, height: int, width: int) -> Array:
    """The second frame: the texture moved by ``matrix``.

    The matrix maps pixels of the first frame to the second. The second frame at ``q``
    shows the texture at ``inverse(matrix) @ q``, and the first frame is the centre of the
    texture.
    """
    image, margin = source
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    inverse = np.linalg.inv(matrix[:, :2])
    dx = xs - matrix[0, 2]
    dy = ys - matrix[1, 2]
    x = inverse[0, 0] * dx + inverse[0, 1] * dy + margin
    y = inverse[1, 0] * dx + inverse[1, 1] * dy + margin
    return np.clip(np.rint(bilinear(image, x, y)), 0, 255).astype(np.uint8)


def centre(source: Canvas, height: int, width: int) -> Array:
    """The first frame: the centre of the texture, ``height`` by ``width``."""
    image, margin = source
    return image[margin : margin + height, margin : margin + width].astype(np.uint8)


def motion(height: int, width: int, shift: tuple[float, float], zoom: float, turn: float) -> Array:
    """A zoom and a turn about the centre of the frame, then a shift, as ``[2, 3]``."""
    angle = np.deg2rad(turn)
    a = zoom * np.cos(angle)
    b = zoom * np.sin(angle)
    centre_point = np.array([(width - 1) / 2, (height - 1) / 2])
    linear = np.array([[a, -b], [b, a]])
    offset = centre_point + np.array(shift) - linear @ centre_point
    return np.column_stack([linear, offset])


def corner_error(estimate: Array, matrix: Array, height: int, width: int) -> float:
    """The largest distance, in pixels, from the truth at the four corners of the frame.

    Both the estimate and the truth are matrices, applied to the corners.
    """
    corners = np.array([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]], float)
    truth = corners @ matrix[:, :2].T + matrix[:, 2]
    found = corners @ estimate[:, :2].T + estimate[:, 2]
    return float(np.abs(truth - found).max())


def scene(
    seed: int, height: int, width: int, object_share: float
) -> tuple[Array, Array, Array, Array, Array]:
    """Two frames, the boxes of the objects in each, and the true matrix.

    The camera moves by a shift of up to 5 % of the width, a zoom within 5 % and a turn
    within 3 degrees. Objects cover ``object_share`` of the frame, each with its own
    texture, and move by their own offsets. Both frames get noise of 3 grey levels.
    """
    rng = np.random.default_rng(seed)
    source = canvas(height, width)
    _, margin = source
    limit = 0.05 * width
    matrix = motion(
        height,
        width,
        (rng.uniform(-limit, limit), rng.uniform(-limit, limit)),
        1 + rng.uniform(-0.05, 0.05),
        rng.uniform(-3, 3),
    )
    first = centre(source, height, width).astype(np.float64)
    second = warp(source, matrix, height, width).astype(np.float64)
    texture = source[0]
    boxes_1: list[list[float]] = []
    boxes_2: list[list[float]] = []
    covered = 0.0
    while covered < object_share * height * width:
        box_w = int(rng.uniform(0.08, 0.2) * width)
        box_h = int(rng.uniform(0.12, 0.3) * height)
        x1 = int(rng.integers(0, width - box_w))
        y1 = int(rng.integers(0, height - box_h))
        x2 = int(np.clip(x1 + rng.integers(-60, 61), 0, width - box_w))
        y2 = int(np.clip(y1 + rng.integers(-60, 61), 0, height - box_h))
        # Each object has its own texture in each frame, taken from the texture beside
        # its place, so that it is not simply the background.
        first[y1 : y1 + box_h, x1 : x1 + box_w] = texture[
            margin + y1 + 37 : margin + y1 + 37 + box_h, margin + x1 + 23 : margin + x1 + 23 + box_w
        ]
        second[y2 : y2 + box_h, x2 : x2 + box_w] = texture[
            margin + y2 + 13 : margin + y2 + 13 + box_h, margin + x2 + 61 : margin + x2 + 61 + box_w
        ]
        boxes_1.append([x1, y1, x1 + box_w, y1 + box_h])
        boxes_2.append([x2, y2, x2 + box_w, y2 + box_h])
        covered += box_w * box_h

    def noisy(frame: Array) -> Array:
        return np.clip(np.rint(frame + rng.normal(0, 3.0, frame.shape)), 0, 255).astype(np.uint8)

    return noisy(first), noisy(second), np.array(boxes_1), np.array(boxes_2), matrix


def run(
    first: Array, second: Array, boxes_1: Any = None, boxes_2: Any = None
) -> tuple[Array, bool]:
    """The motion from ``first`` to ``second`` with the given boxes, and ``ok``."""
    camera = CameraMotion()
    camera.update(first, boxes=boxes_1)
    matrix = camera.update(second, boxes=boxes_2)
    return matrix, camera.ok


def test_camera_accepts_misaligned_boxes_and_native_image_layouts() -> None:
    first = natural(9, 120, 160)
    second = first.copy()
    boxes = np.array([[10.0, 10.0, 40.0, 60.0], [70.0, 20.0, 120.0, 100.0]])
    expected, expected_ok = run(first, second, boxes, boxes)
    misaligned = np.ndarray(
        boxes.shape, dtype=np.float64, buffer=bytearray(boxes.nbytes + 8), offset=1
    )
    misaligned[:] = boxes
    assert not misaligned.flags.aligned
    found, ok = run(first, second, misaligned, boxes)
    assert ok == expected_ok
    np.testing.assert_array_equal(found, expected)

    reversed_first = first[::-1].copy()[::-1]
    odd_first = np.ndarray(
        (120, 160, 3),
        dtype=np.uint8,
        buffer=bytearray(120 * 481),
        strides=(481, 3, 1),
    )
    odd_first[:] = first
    for image in (np.asfortranarray(first), reversed_first, odd_first):
        native = _core._CameraMotion(640)
        assert np.array_equal(native.update(image, boxes)[0], IDENTITY)


def test_equal_images_give_identity() -> None:
    image = natural(1, 360, 640)
    camera = CameraMotion()
    first = camera.update(image)
    assert np.array_equal(first, IDENTITY)
    assert not camera.ok
    second = camera.update(image)
    np.testing.assert_allclose(second, IDENTITY, atol=1e-9)
    assert camera.ok


@pytest.mark.parametrize(
    ("shift", "zoom", "turn"),
    [
        ((40.0, -25.0), 1.0, 0.0),
        ((-60.0, 0.0), 1.0, 0.0),
        ((0.0, 0.0), 1.03, 0.0),
        ((0.0, 0.0), 0.97, 0.0),
        ((0.0, 0.0), 1.0, 2.0),
        ((0.0, 0.0), 1.0, -2.0),
        ((30.0, 20.0), 1.02, 1.5),
    ],
)
def test_known_motion(shift: tuple[float, float], zoom: float, turn: float) -> None:
    height, width = 720, 1280
    source = canvas(height, width)
    matrix = motion(height, width, shift, zoom, turn)
    found, ok = run(centre(source, height, width), warp(source, matrix, height, width))
    assert ok
    assert corner_error(found, matrix, height, width) < 0.3


def test_objects_moving_on_their_own_inside_boxes() -> None:
    first, second, boxes_1, boxes_2, matrix = scene(3, 540, 960, object_share=0.25)
    found, ok = run(first, second, boxes_1, boxes_2)
    assert ok
    assert corner_error(found, matrix, 540, 960) < ACCURACY_PX


def test_accuracy_target_over_random_seeds() -> None:
    """At 1920 x 1080, 95 % of random warps land within 0.5 px at the frame corners."""
    seeds = range(24)
    within = 0
    for seed in seeds:
        first, second, boxes_1, boxes_2, matrix = scene(seed, 1080, 1920, object_share=0.2)
        found, _ = run(first, second, boxes_1, boxes_2)
        within += corner_error(found, matrix, 1080, 1920) <= ACCURACY_PX
    assert within >= TARGET_SHARE * len(seeds)


def test_blank_constant_and_noise_images_give_no_motion() -> None:
    rng = np.random.default_rng(11)
    pairs = [
        (np.zeros((240, 320, 3), np.uint8), np.zeros((240, 320, 3), np.uint8)),
        (np.full((240, 320, 3), 90, np.uint8), np.full((240, 320, 3), 90, np.uint8)),
        (
            rng.integers(0, 256, (240, 320, 3), dtype=np.uint8),
            rng.integers(0, 256, (240, 320, 3), dtype=np.uint8),
        ),
    ]
    for first, second in pairs:
        matrix, ok = run(first, second)
        assert np.all(np.isfinite(matrix))
        # Flat images have no corners, and unrelated noise must not agree with itself.
        assert not ok
        np.testing.assert_allclose(matrix, IDENTITY, atol=1e-12)


def test_reset_starts_again_and_ok_is_read_only() -> None:
    image = natural(2, 360, 640)
    camera = CameraMotion()
    camera.update(image)
    camera.update(image)
    assert camera.ok
    camera.reset()
    assert not camera.ok
    matrix = camera.update(image)
    assert np.array_equal(matrix, IDENTITY)
    assert not camera.ok
    with pytest.raises(AttributeError):
        camera.ok = True  # type: ignore[misc]


def test_image_size_change_raises_and_changes_nothing() -> None:
    image = natural(4, 360, 640)
    camera = CameraMotion()
    camera.update(image)
    camera.update(image)
    with pytest.raises(ValueError, match="image has shape"):
        camera.update(image[:, :600])
    assert camera.ok
    np.testing.assert_allclose(camera.update(image), IDENTITY, atol=1e-9)
    camera.reset()
    camera.update(image[:, :600])


def test_channels_must_not_change_and_colour_order_does_not_matter() -> None:
    colour = natural(5, 360, 640)
    grey = np.ascontiguousarray(colour[..., 0])
    camera = CameraMotion()
    camera.update(colour)
    with pytest.raises(ValueError, match="image has shape"):
        camera.update(grey)
    camera.reset()
    camera.update(grey)
    with pytest.raises(ValueError, match="image has shape"):
        camera.update(colour)
    # RGB and BGR give the same grey levels, so the same motion.
    first, second, _, _, _ = scene(6, 360, 640, object_share=0.0)
    rgb = CameraMotion()
    bgr = CameraMotion()
    rgb.update(first)
    bgr.update(np.ascontiguousarray(first[..., ::-1]))
    assert np.array_equal(rgb.update(second), bgr.update(np.ascontiguousarray(second[..., ::-1])))


def test_small_images() -> None:
    with pytest.raises(ValueError, match="at least 32 pixels"):
        CameraMotion().update(np.zeros((31, 200), np.uint8))
    with pytest.raises(ValueError, match="at least 32 pixels"):
        CameraMotion().update(np.zeros((1, 1, 3), np.uint8))
    tiny = natural(8, 32, 32)
    camera = CameraMotion()
    assert np.array_equal(camera.update(tiny), IDENTITY)
    camera.update(tiny)
    assert camera.ok


def test_image_is_checked_after_shrinking() -> None:
    # Shrunk by 5 for the default size of 640, 96 rows and 3000 columns become 19 and 600.
    with pytest.raises(ValueError, match="at least 32 pixels"):
        CameraMotion().update(np.zeros((96, 3000), np.uint8))


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((120, 160, 3), np.float64),
        np.zeros((120, 160, 3), np.int32),
        np.zeros((120, 160, 3), np.uint16),
        np.zeros((120, 160, 4), np.uint8),
        np.zeros((120, 160, 1), np.uint8),
        np.zeros((120,), np.uint8),
        np.zeros((2, 120, 160, 3), np.uint8),
    ],
)
def test_wrong_images_are_rejected(image: Array) -> None:
    with pytest.raises(ValueError, match="image"):
        CameraMotion().update(image)


@pytest.mark.parametrize(
    "boxes",
    [
        np.zeros((2, 3)),
        np.zeros((2, 5)),
        np.array([[0.0, 0.0, np.nan, 10.0]]),
        np.array([[0.0, 0.0, np.inf, 10.0]]),
        np.array([["a", "b", "c", "d"]]),
        np.array([[True, False, True, False]]),
        [[1, 2, 3]],
    ],
)
def test_wrong_boxes_are_rejected(boxes: Any) -> None:
    with pytest.raises(ValueError, match="boxes"):
        CameraMotion().update(natural(9, 120, 160), boxes=boxes)


@pytest.mark.parametrize("size", [63, 4097, 0, -640, True, 640.0, "640", None])
def test_wrong_size_is_rejected(size: Any) -> None:
    with pytest.raises(ValueError, match="size"):
        CameraMotion(size=size)


def test_size_option_shrinks_to_its_longer_side() -> None:
    first, second, _, _, matrix = scene(12, 1080, 1920, object_share=0.0)
    found, ok = run(first, second)
    assert ok
    assert corner_error(found, matrix, 1080, 1920) < ACCURACY_PX
    # A size of 1280 shrinks by 2, and a size of 1920 does not shrink at all. Both have
    # enough levels for this shift, and are as accurate.
    for size in (1280, 1920):
        camera = CameraMotion(size=size)
        camera.update(first)
        found = camera.update(second)
        assert camera.ok, f"size {size}"
        assert corner_error(found, matrix, 1080, 1920) < ACCURACY_PX, f"size {size}"


def test_boxes_of_any_number_type_and_no_boxes_agree() -> None:
    first, second, boxes_1, boxes_2, _ = scene(13, 540, 960, object_share=0.2)
    reference, _ = run(first, second, boxes_1, boxes_2)
    variants: list[Any] = [
        boxes_2.astype(np.float32),
        boxes_2.astype(np.int64),
        boxes_2.tolist(),
        np.asfortranarray(boxes_2),
    ]
    for variant in variants:
        found, _ = run(first, second, boxes_1, variant)
        np.testing.assert_allclose(found, reference, atol=1e-9)
    camera = CameraMotion()
    camera.update(first, boxes=None)
    none = camera.update(second, boxes=None)
    camera = CameraMotion()
    camera.update(first, boxes=[])
    np.testing.assert_array_equal(camera.update(second, boxes=np.empty((0, 4))), none)


def test_boxes_past_the_edge_are_fine() -> None:
    first, second, boxes_1, boxes_2, _ = scene(14, 540, 960, object_share=0.2)
    beyond = boxes_2 + np.array([-500.0, -300.0, 500.0, 300.0])
    camera = CameraMotion()
    camera.update(first, boxes=boxes_1)
    camera.update(second, boxes=beyond)


def test_non_contiguous_images_give_the_same_motion() -> None:
    first, second, _, _, _ = scene(15, 360, 640, object_share=0.0)
    expected, _ = run(first, second)
    fortran, _ = run(np.asfortranarray(first), np.asfortranarray(second))
    np.testing.assert_array_equal(fortran, expected)
    wide = np.zeros((360, 1280, 3), np.uint8)
    wide[:, :640] = first
    strided, _ = run(wide[:, :640], wide[:, :640])
    np.testing.assert_allclose(strided, IDENTITY, atol=1e-9)


def test_the_same_frames_give_the_same_motion_every_time() -> None:
    first, second, boxes_1, boxes_2, _ = scene(16, 360, 640, object_share=0.1)
    once = run(first, second, boxes_1, boxes_2)
    for _ in range(2):
        again = run(first, second, boxes_1, boxes_2)
        assert np.array_equal(again[0], once[0])
        assert again[1] == once[1]
    camera = CameraMotion()
    camera.update(first, boxes=boxes_1)
    before = camera.update(second, boxes=boxes_2)
    camera.reset()
    camera.update(first, boxes=boxes_1)
    assert np.array_equal(camera.update(second, boxes=boxes_2), before)


def test_two_threads_on_one_estimator_raise_runtime_error() -> None:
    frames = [natural(20 + k, 1080, 1920) for k in range(2)]
    camera = CameraMotion()
    camera.update(frames[0])
    problems: list[str] = []
    refused = [0]
    stop = time.monotonic() + 0.5

    def worker(start: int) -> None:
        count = start
        while time.monotonic() < stop:
            try:
                camera.update(frames[count % 2])
            except RuntimeError as error:
                if "already in use by another thread" not in str(error):
                    problems.append(str(error))
                refused[0] += 1
            except Exception as error:
                problems.append(repr(error))
            count += 1

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert problems == []
    assert refused[0] > 0


def test_native_shrink_matches_reference() -> None:
    rng = np.random.default_rng(30)
    for shape, factor in [((97, 130, 3), 3), ((64, 64), 2), ((100, 101, 3), 1), ((70, 70), 5)]:
        image = rng.integers(0, 256, shape, dtype=np.uint8)
        found = hooks._testing_shrink(image, factor)
        np.testing.assert_allclose(found, shrink(image, factor), rtol=1e-6, atol=1e-4)


def test_native_pyramid_level_matches_reference() -> None:
    rng = np.random.default_rng(31)
    plane = rng.uniform(0, 255, (41, 58)).astype(np.float32)
    found = hooks._testing_downsample(plane)
    np.testing.assert_allclose(found, pyramid_level(plane.astype(np.float64)), rtol=1e-5, atol=1e-3)


def test_native_corner_score_matches_reference() -> None:
    rng = np.random.default_rng(32)
    plane = rng.uniform(0, 255, (40, 52)).astype(np.float32)
    found = hooks._testing_corner_scores(plane, 3)
    for y, x in [(3, 3), (10, 20), (20, 25), (36, 48), (25, 4)]:
        expected = corner_score(plane.astype(np.float64), y, x)
        assert abs(found[y, x] - expected) <= 1e-3 * max(1.0, abs(expected))
    assert found[0, 0] == 0.0


def test_native_least_squares_matches_reference() -> None:
    rng = np.random.default_rng(33)
    starts = rng.uniform(0, 300, (20, 2))
    angle, scale, shift = 0.03, 1.02, np.array([4.0, -7.0])
    rotation = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    ends = starts @ rotation.T + shift + rng.normal(0, 0.2, starts.shape)
    pairs = np.column_stack([starts, ends])
    found = hooks._testing_least_squares(pairs)
    np.testing.assert_allclose(found, least_squares(pairs), rtol=1e-7, atol=1e-7)
    a, b, tx, ty = found
    np.testing.assert_allclose([a, b], [scale * np.cos(angle), scale * np.sin(angle)], atol=0.01)
    np.testing.assert_allclose([tx, ty], shift, atol=0.5)


@cache
def plain_background(seed: int, height: int, width: int, contrast: float) -> Array:
    """A weakly textured background: the test texture scaled down about grey 128."""
    texture = natural(seed, height, width).astype(np.float64)
    return np.clip(np.rint(128 + (texture - 128) * contrast), 0, 255)


@pytest.mark.parametrize("contrast", [0.02, 0.05, 0.1])
def test_moving_objects_on_a_plain_background_do_not_move_a_fixed_camera(contrast: float) -> None:
    """Five textured objects move 12 px; their boxes are exact and the camera is still.

    The outline of an object, just outside its box, is the strongest corner on a plain
    background. No corner may be taken within 4 shrunk pixels of a box.
    """
    height, width = 1080, 1920
    objects = natural(9, 400, 200).astype(np.float64)
    rng = np.random.default_rng(3)
    spots = [
        (int(rng.integers(50, width - 300)), int(rng.integers(50, height - 450))) for _ in range(5)
    ]

    def frame(shift: int) -> tuple[Array, Array]:
        image = plain_background(3, height, width, contrast).copy()
        boxes = []
        for x, y in spots:
            image[y : y + 400, x + shift : x + shift + 200] = objects
            boxes.append([x + shift, y, x + shift + 200, y + 400])
        noisy = np.clip(np.rint(image + rng.normal(0, 2, image.shape)), 0, 255)
        return noisy.astype(np.uint8), np.array(boxes, dtype=np.float64)

    first, first_boxes = frame(0)
    second, second_boxes = frame(12)
    camera = CameraMotion()
    camera.update(first, boxes=first_boxes)
    found = camera.update(second, boxes=second_boxes)
    assert corner_error(found, IDENTITY, height, width) < ACCURACY_PX


@pytest.mark.parametrize("shift", [60, 100, 150, 200])
def test_shifts_up_to_200_px_at_1080p_for_sizes_640_1280_and_1920(shift: int) -> None:
    height, width = 1080, 1920
    source = canvas(height, width)
    matrix = motion(height, width, (shift, 0.3 * shift), 1.0, 0.0)
    second = warp(source, matrix, height, width)
    for size in (640, 1280, 1920):
        camera = CameraMotion(size=size)
        camera.update(centre(source, height, width))
        found = camera.update(second)
        assert camera.ok, f"size {size}"
        assert corner_error(found, matrix, height, width) < ACCURACY_PX, f"size {size}"


@pytest.mark.parametrize(
    ("boxes", "row"),
    [
        ([[10, 20, 5, 40]], 0),
        ([[0, 0, 10, 10], [50, 50, 40, 60]], 1),
        ([[0, 0, 10, 10], [0, 50, 10, 40]], 1),
        ([[0, 0, 10, 10], [0, 0, 20, 20], [30, 30, 25, 60]], 2),
    ],
)
def test_a_box_with_x2_or_y2_below_its_first_corner_names_the_first_such_row(
    boxes: list[list[float]], row: int
) -> None:
    camera = CameraMotion()
    with pytest.raises(ValueError, match=rf"boxes\[{row}\] has x2 < x1 or y2 < y1"):
        camera.update(natural(9, 120, 160), boxes=boxes)
    # Nothing was taken: the next image is the first one.
    assert np.array_equal(camera.update(natural(9, 120, 160)), IDENTITY)


def test_empty_boxes_and_zero_width_boxes_are_fine() -> None:
    image = natural(9, 120, 160)
    camera = CameraMotion()
    camera.update(image, boxes=[[5, 5, 5, 40], [10, 10, 60, 10]])
    camera.update(image, boxes=np.empty((0, 4)))


@pytest.mark.parametrize(
    ("height", "width", "shift"),
    [
        (600, 800, (80.0, 24.0)),  # shrunk by 2 to 400 x 300 for the default size
        (300, 400, (40.0, 12.0)),  # not shrunk: 400 x 300
        (100, 100, (10.0, 3.0)),  # not shrunk: 100 x 100, the smallest with 32 pixels per level
    ],
)
def test_levels_follow_shifts_on_small_images_too(
    height: int, width: int, shift: tuple[float, float]
) -> None:
    """Small images keep their four levels, so a shift of a tenth of the frame is followed.

    The shift is 10 % of the width. The committed rule, with three levels here, lost it.
    """
    margin = int(2 * max(abs(value) for value in shift)) + 8
    image = natural(7, height + 2 * margin, width + 2 * margin).astype(np.float32)
    source = (image, margin)
    matrix = motion(height, width, shift, 1.0, 0.0)
    camera = CameraMotion()
    camera.update(centre(source, height, width))
    found = camera.update(warp(source, matrix, height, width))
    assert camera.ok
    assert corner_error(found, matrix, height, width) < ACCURACY_PX
