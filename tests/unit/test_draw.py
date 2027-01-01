"""Drawing boxes, labels and trails with ``tracky.draw.Drawer``."""

import math

import numpy as np
import pytest

pytest.importorskip("skia")

from tracky.draw import Drawer, _trail_indices
from tracky.tracks import Tracks


def make_tracks(
    boxes: list[list[float]],
    *,
    ids: list[int] | None = None,
    classes: list[int] | None = None,
) -> Tracks:
    array = np.asarray(boxes, dtype=np.float32)
    if array.size == 0:
        array = np.empty((0, 5 if boxes and len(boxes[0]) == 5 else 4), dtype=np.float32)
    count = len(array)
    track_ids = (
        np.arange(1, count + 1, dtype=np.int64) if ids is None else np.array(ids, dtype=np.int64)
    )
    class_ids = (
        np.zeros(count, dtype=np.int32) if classes is None else np.array(classes, dtype=np.int32)
    )
    return Tracks(
        (
            track_ids,
            array,
            np.ones(count, dtype=np.float32),
            class_ids,
            np.zeros(count, dtype=np.int32),
            np.ones(count, dtype=np.uint8),
            np.zeros(count, dtype=np.float32),
            np.zeros(count, dtype=np.float32),
        )
    )


def test_arguments_are_checked() -> None:
    with pytest.raises(ValueError, match="names"):
        Drawer(names=42)
    with pytest.raises(ValueError, match="names"):
        Drawer(names={-1: "person"})
    with pytest.raises(ValueError, match="names"):
        Drawer(names={0: 1})
    with pytest.raises(ValueError, match="trail_s"):
        Drawer(trail_s=-1)
    with pytest.raises(ValueError, match="trail_s"):
        Drawer(trail_s=True)
    with pytest.raises(ValueError, match="boxes"):
        Drawer(boxes=1)
    with pytest.raises(ValueError, match="labels"):
        Drawer(labels="yes")
    with pytest.raises(ValueError, match="brightness"):
        Drawer(brightness=1.5)
    with pytest.raises(ValueError, match="color_order"):
        Drawer(color_order="bgrx")


def test_draw_checks_image_tracks_and_time() -> None:
    drawer = Drawer()
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    tracks = make_tracks([[5, 5, 15, 15]])
    with pytest.raises(ValueError, match="image"):
        drawer.draw(image.astype(np.float32), tracks, 0.0)
    with pytest.raises(ValueError, match="image"):
        drawer.draw(np.zeros((20, 30), dtype=np.uint8), tracks, 0.0)
    with pytest.raises(ValueError, match="tracks"):
        drawer.draw(image, object(), 0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="time"):
        drawer.draw(image, tracks, float("nan"))
    drawer.draw(image, tracks, 1.0)
    with pytest.raises(ValueError, match="backwards"):
        drawer.draw(image, tracks, 0.9)
    drawer.draw(image, tracks, 1.0)


def test_pixels_change_in_and_near_the_box_not_far_away() -> None:
    image = np.full((120, 200, 3), 90, dtype=np.uint8)
    tracks = make_tracks([[70, 35, 130, 95]])
    drawer = Drawer(names=["person"], brightness=1.0, trail_s=0.0)
    out = drawer.draw(image, tracks, 0.0)
    assert out is not image
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    assert out.flags.c_contiguous
    assert not np.shares_memory(out, image)
    assert not np.any(out[0:10, 0:30] != image[0:10, 0:30])
    assert np.any(out[35:96, 70:131] != image[35:96, 70:131])
    assert np.any(out[28:102, 63:138] != image[28:102, 63:138])
    np.testing.assert_array_equal(image, 90)


def test_brightness_dims_the_frame() -> None:
    image = np.full((30, 40, 3), 200, dtype=np.uint8)
    tracks = make_tracks([])
    dimmed = Drawer(brightness=0.5, boxes=False, labels=False).draw(image, tracks, 0.0)
    np.testing.assert_array_equal(dimmed, 100)


def test_brightness_matches_the_old_truncation_within_one_level() -> None:
    image = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    tracks = make_tracks([])
    for brightness in (0.5, 0.86, 0.9):
        dimmed = Drawer(brightness=brightness, boxes=False, labels=False).draw(image, tracks, 0.0)
        expected = (image.astype(np.float32) * brightness).astype(np.uint8)
        assert np.abs(dimmed.astype(int) - expected.astype(int)).max() <= 1


def test_trails_use_at_most_24_segments_and_keep_both_ends() -> None:
    for count in (2, 4, 25, 26, 72, 200):
        indices = _trail_indices(count)
        assert len(indices) <= 25
        assert indices[0] == 0
        assert indices[-1] == count - 1
        assert indices == sorted(set(indices))
        if count > 25:
            assert len(indices) == 25


def test_small_jitter_of_a_wide_box_draws_no_trail() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    drawer = Drawer(boxes=False, labels=False, brightness=1.0, trail_s=1.0)
    positions = [35, 55, 35, 55, 35, 55]
    for step, x1 in enumerate(positions):
        tracks = make_tracks([[x1, 20, x1 + 100, 80]], ids=[1])
        out = drawer.draw(image, tracks, step / 10)
        assert not np.any(out != image)


def test_color_order_and_input_layout() -> None:
    base = np.zeros((60, 90, 3), dtype=np.uint8)
    image = base[::-1, ::-1]
    original = image.copy()
    tracks = make_tracks([[20, 15, 70, 45]])
    bgr = Drawer(brightness=1.0, boxes=True, labels=False, trail_s=0.0, color_order="bgr")
    rgb = Drawer(brightness=1.0, boxes=True, labels=False, trail_s=0.0, color_order="rgb")
    out_bgr = bgr.draw(image, tracks, 0.0)
    out_rgb = rgb.draw(image, tracks, 0.0)
    assert out_bgr.flags.c_contiguous
    assert out_rgb.flags.c_contiguous
    np.testing.assert_array_equal(image, original)
    changed = np.any(out_bgr != 0, axis=2)
    assert changed.any()
    difference = out_bgr[changed].astype(int) - out_rgb[changed][:, ::-1].astype(int)
    assert np.abs(difference).max() <= 4
    assert np.all(out_bgr[~changed] == 0)


@pytest.mark.parametrize(
    "box",
    [
        [-200, 20, -150, 50],
        [250, 20, 300, 50],
        [20, -100, 80, -50],
        [20, 200, 80, 250],
        [-50, -50, 150, 150],
    ],
)
def test_label_stays_inside_the_image_at_every_edge(box: list[float]) -> None:
    image = np.full((80, 120, 3), 60, dtype=np.uint8)
    drawer = Drawer(names=["person"], boxes=False, labels=True, brightness=1.0, trail_s=0.0)
    out = drawer.draw(image, make_tracks([box], ids=[12345]), 0.0)
    changed = np.any(out != image, axis=2)
    assert changed.any()
    ys, xs = np.nonzero(changed)
    assert xs.min() >= 0
    assert ys.min() >= 0
    assert xs.max() < image.shape[1]
    assert ys.max() < image.shape[0]


def test_label_falls_back_for_characters_the_font_lacks() -> None:
    image = np.full((60, 160, 3), 40, dtype=np.uint8)
    drawer = Drawer(names=["人😀"], boxes=False, brightness=1.0, trail_s=0.0)
    out = drawer.draw(image, make_tracks([[30, 20, 80, 50]]), 0.0)
    assert np.any(out != image)


def test_trail_appears_fades_and_is_forgotten() -> None:
    image = np.zeros((80, 200, 3), dtype=np.uint8)
    drawer = Drawer(boxes=False, labels=False, brightness=1.0, trail_s=1.0)
    for step in range(5):
        time = step / 10
        tracks = make_tracks([[20 + 25 * step, 30, 40 + 25 * step, 60]], ids=[1])
        out = drawer.draw(image, tracks, time)
    changed = np.any(out != image, axis=2)
    assert changed.any()
    assert changed[:, :60].any()
    out = drawer.draw(image, make_tracks([]), 0.45)
    assert np.any(out != image)
    out = drawer.draw(image, make_tracks([]), 0.95)
    assert not np.any(out != image)
    assert not drawer._trails
    drawer.reset()
    assert not drawer._trails


def test_rotated_box_turns_with_the_counter_clockwise_angle() -> None:
    image = np.zeros((160, 200, 3), dtype=np.uint8)
    angle = math.pi / 4
    box = [100.0, 80.0, 100.0, 10.0, angle]
    drawer = Drawer(names=["car"], brightness=1.0, trail_s=0.0)
    out = drawer.draw(image, make_tracks([box], ids=[1]), 0.0)
    assert np.any(out != image)
    # The width axis of a positive angle goes up-right in image coordinates.
    assert np.any(out[50:62, 118:132] != 0)
    assert not np.any(out[98:112, 118:132] != 0)


def test_rotated_trail_starts_from_the_centre() -> None:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    drawer = Drawer(boxes=False, labels=False, brightness=1.0, trail_s=1.0)
    for step in range(5):
        time = step / 10
        box = [30 + 20 * step, 60.0, 30.0, 12.0, 0.5]
        out = drawer.draw(image, make_tracks([box], ids=[2]), time)
    # The trail follows the centres, near y=60, not the lower edge of a box.
    changed = np.any(out != image, axis=2)
    assert changed.any()
    assert changed[52:69].any()
    assert not changed[10:45].any()


@pytest.mark.parametrize(("width", "height"), [(1, 1), (3, 5), (33, 17), (2, 40)])
def test_odd_and_tiny_image_sizes(width: int, height: int) -> None:
    image = np.full((height, width, 3), 30, dtype=np.uint8)
    drawer = Drawer(names=["person"], brightness=1.0, trail_s=1.0)
    tracks = make_tracks([[0, 0, width, height]], ids=[1])
    out = drawer.draw(image, tracks, 0.0)
    assert out.shape == (height, width, 3)
    assert out.dtype == np.uint8
    assert out.flags.c_contiguous


def test_empty_tracks_return_a_copy_of_the_frame() -> None:
    image = np.full((40, 60, 3), 77, dtype=np.uint8)
    tracks = make_tracks([])
    drawer = Drawer(brightness=1.0)
    out = drawer.draw(image, tracks, 0.0)
    np.testing.assert_array_equal(out, image)
    assert out is not image
    assert not np.shares_memory(out, image)


def test_long_runs_keep_memory_bounded() -> None:
    image = np.zeros((24, 24, 3), dtype=np.uint8)
    drawer = Drawer(boxes=False, labels=False, brightness=1.0, trail_s=1.0)
    for frame in range(400):
        time = frame / 20
        box = [[2 + (frame % 10), 2, 12 + (frame % 10), 12]]
        drawer.draw(image, make_tracks(box, ids=[frame + 1]), time)
    assert len(drawer._trails) <= 25
    assert all(len(trail) <= 25 for trail in drawer._trails.values())


def test_time_must_not_go_backwards_and_reset_clears_the_clock() -> None:
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    tracks = make_tracks([[10, 10, 30, 30]])
    drawer = Drawer(trail_s=1.0)
    drawer.draw(image, tracks, 2.0)
    with pytest.raises(ValueError, match="backwards"):
        drawer.draw(image, tracks, 1.5)
    assert drawer._last_time == 2.0
    drawer.reset()
    assert drawer._last_time is None
    assert not drawer._trails
    drawer.draw(image, tracks, 0.0)
