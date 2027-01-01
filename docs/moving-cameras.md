# Moving cameras

When the camera pans, zooms, or shakes, every object shifts in the image, and a fast pan can make
objects lose their IDs. `tracky.CameraMotion` measures how the background moved between two frames.
Pass its matrix to `update` as `camera=`, and the tracks move with the background before tracky
compares them with the new boxes.

On the MOT17 videos with a moving camera, this raised the HOTA of `botsort` by up to 10.6 points,
though on two of the four it changed almost nothing. [Accuracy](accuracy.md#moving-cameras) has the
numbers. A 1080p frame takes about 0.7 ms on one thread of an Apple M5 at the default `size`,
excluding the tracker update.

If the camera never moves, leave `camera=` out.

## Measure the camera in your loop

```python
# Not run here: needs a video and a detector.
camera = tracky.CameraMotion()
tracker = tracky.Tracker("tracky", fps=30, image_size=(1920, 1080))
for frame in video:  # uint8 [height, width, 3] or [height, width]
    dets = detect(frame)
    matrix = camera.update(frame, boxes=dets[:, :4])
    tracks = tracker.update(dets, camera=matrix)
```

Replace `video` and `detect` with your own loop. `camera=` works with every preset. With `tracky`,
pass `image_size` as well: it lets the preset find objects again when they leave the picture during
a pan and come back.

Follow these rules:

- Call `camera.update` once for each frame, in order, and pass its matrix to `tracker.update` for
  the same frame. Each matrix starts from the frame before, so do not leave one out.
- Pass the detected boxes in pixels of the same image. `CameraMotion` follows points in the
  background and skips those on the boxes, because objects can move on their own.
- If you shrink the image first, scale the boxes, and scale the matrix's shift back.
- If `tracker.update` raises and you try again, reuse the matrix. Measuring the same image twice
  measures zero motion.
- For a new video, call `camera.reset()` and `tracker.reset()`.

`CameraMotion.update` takes an image that is `uint8` with shape `[height, width]` or
`[height, width, 3]`, and optional boxes with shape `[N, 4]` as `x1, y1, x2, y2` pixels. Each box
must satisfy `x2 >= x1` and `y2 >= y1`; boxes may extend past the image. The estimator downsizes the
longer side to at most `size` by an integer factor, and both sides of the result must be at least
32 pixels. Every frame must keep the shape of the first frame until `reset()`. A bad image, bad
box, changed shape, or too-small image raises `ValueError` and changes nothing. Calling `update` from
another thread while a call is active raises `RuntimeError`.

## Verify on a synthetic pan

This street pans by 20 pixels in each frame, with one car in it:

```python
import numpy as np
import tracky

rng = np.random.default_rng(1)
street = np.kron(rng.integers(40, 220, (15, 20)), np.ones((16, 16))).astype(np.uint8)


def pan_frame(pan):
    """The street panned right by `pan` pixels, and one car in it, as a detector finds it."""
    image = np.roll(street, pan, axis=1)
    car = [100 + pan, 120, 160 + pan, 180]
    return image, np.array([[*car, 0.9, 0]], dtype=np.float32)


camera = tracky.CameraMotion()
tracker = tracky.Tracker("tracky", fps=30)
for pan in (0, 20, 40):
    image, dets = pan_frame(pan)
    matrix = camera.update(image, boxes=dets[:, :4])
    tracks = tracker.update(dets, camera=matrix)
    print(tracks.ids, camera.ok, matrix[0, 2].round(1))
```

```text
[] False 0.0
[1] True 20.0
[1] True 20.0
```

The first frame has nothing to compare with, so `camera.ok` is False and the matrix is the
identity. From the second frame, `matrix[0, 2]` reports the 20-pixel shift to the right.

## When the measurement is wrong

`camera.ok` says whether the last `update` measured a motion. It is False for the first image, after
`reset()` and when too few points agree. The matrix then means "no motion", so you can still pass
it.

On a plain wall, empty sky, or fog, a moving object can be mistaken for camera motion while `ok`
stays True. When the background has too little texture, omit `camera=`; `ok` does not detect this
failure.

`CameraMotion(size=640)` shrinks each image until its longer side is at most `size` pixels, from 64
to 4096. Smaller sizes are faster; larger sizes keep finer levels and follow larger pans. At 1920,
a 1080p frame is not shrunk and the coarsest level follows shifts of about 200 pixels.

## Use a motion you already know

If a gimbal, a motion sensor, or another library gives you the motion, pass the matrix yourself. It
is `[[a, b, tx], [c, d, ty]]` in pixels, and maps a point `(x, y)` of the previous frame to
`(a x + b y + tx, c x + d y + ty)` in this one:

| Motion | Values |
|---|---|
| Pan | `tx`, `ty` |
| Zoom | `a` and `d`; above 1 zooms in |
| Turn | `b` and `c` |

```python
# The camera panned left, so the background moved 300 px to the right in the image.
moving = tracky.Tracker("botsort", fps=30)
moving.update(np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32))
shifted = np.array([[300, 0, 310, 10, 0.9, 0]], dtype=np.float32)
print(moving.update(shifted, camera=[[1, 0, 300], [0, 1, 0]]).ids)
```

```text
[1]
```

Without `camera=`, the same object would get a new ID.

The matrix must be a numeric `[2, 3]` array with finite values and the determinant `a d - b c`
above 0, so the transform does not mirror or flatten the image. Each axis stretch, the norm of
each column of the 2x2 linear part, must be from 0.01 to 100. Each shift must be at most 1,000,000
pixels in magnitude. Otherwise `update` raises `ValueError` and changes nothing.

When `on_bad_time="skip"` skips a frame, the tracker keeps its matrix and combines it with the next
one. If the combined matrix is outside these limits, `update` raises `ValueError`. Pass
`camera=None` to track with the motion kept so far, or call `reset()`.
