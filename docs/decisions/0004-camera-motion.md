# 0004: Camera motion and `botsort`

Status: accepted 2026-12-29.

When the camera moves, every object shifts in the image, and predictions made from
the previous frame are off. This page covers three things: telling a tracker how the
camera moved, measuring that from the video, and the `botsort` preset (Aharon et al.,
"BoT-SORT: Robust Associations Multi-Pedestrian Tracking", 2022, arXiv 2206.14651),
for now without appearance. Sources are the papers alone.

```python
camera = tracky.CameraMotion()
tracker = tracky.Tracker("botsort", fps=30)
for frame in video:                       # [height, width, 3] or [height, width], uint8
    dets = detect(frame)
    tracks = tracker.update(dets, camera=camera.update(frame, boxes=dets[:, :4]))
```

`camera=` takes any `[2, 3]` matrix, so one from another library, an IMU or a gimbal works
as well. It works with every tracker, not only `botsort`.

## Part 1: `update(..., camera=matrix)`

The matrix `[[a, b, tx], [c, d, ty]]` maps pixel coordinates in the frame of the previous
`update` call to pixel coordinates in this one: `x' = a x + b y + tx`,
`y' = c x + d y + ty`. `None`, the default, means no camera motion and costs nothing.

**Checks.** Shape `[2, 3]`, numbers, all finite, `a d - b c > 0`, both stretches (below)
between 0.01 and 100, and `|tx|, |ty|` at most 1,000,000. Anything else is a `ValueError`
that names `camera`, and nothing changes. The matrix is checked after the time and before
the detections.

**When it applies.** Before the tracks are predicted to the new time. The first frame, and
the first after `reset()`, have no tracks to move, so the matrix is checked and has no
effect. If a frame is skipped (`on_bad_time="skip"`), its matrix is kept and combined with
the next one, because the next matrix starts from the skipped frame. A call that raises
changes nothing: the matrix it was given is not kept, and a matrix kept from skipped frames
stays. If the kept matrix and the given one combine to a matrix outside the limits, the call
raises and the frame is refused. The next call can then send `camera=None`, which tracks with
the motion kept so far, or call `reset()`, which forgets it. `reset()` also forgets a kept matrix.

**What it changes.** With the stretches `sx = hypot(a, c)` and `sy = hypot(b, d)`:

| | Becomes |
|---|---|
| centre `(x, y)` | `(a x + b y + tx, c x + d y + ty)` |
| its velocity `(u, v)` | `(a u + b v, c u + d v)` |
| width and height, and their velocities | `sx` times the width, `sy` times the height |
| each of the three (co)variances of centre x and y | `a^2 X + b^2 Y` and `c^2 X + d^2 Y`, with `X` and `Y` those of x and y |
| those of width and height | `sx^2` and `sy^2` times |
| observed boxes (`o[0]`, `o[1]`, ...) | centre and size as above. Their times stay |
| the filter state kept for `replay_gaps` | like the filter itself |

Sizes stop at the smallest size (0.01 px) as elsewhere. The frame for the edge rule is the
image, so it needs no change.

The observed boxes are moved in `f64`. The average velocity of `cbiou` is taken from their centres
in `f64` too, so that a short gap does not turn rounding into speed.

**Differences from the papers.** BoT-SORT multiplies width and height by the 2x2 part as if
they were a point. For a turning camera that mixes width into height, so we use the
stretches. Our filter keeps x and y independent, so the covariance that a turn creates between
them is dropped. For pans and zooms, which have no turn, nothing is lost. BoT-SORT applies the matrix after the
prediction and Deep OC-SORT before; for the position both give the same.

## Part 2: `CameraMotion`

Measures how the background moved between two images. From BoT-SORT, 3.2: corners in the
background, followed by sparse optical flow, and a robust fit. Written from:

- corners: Shi and Tomasi, "Good Features to Track", CVPR 1994
- optical flow: Lucas and Kanade, 1981, with image pyramids as in Bouguet, "Pyramidal
  Implementation of the Lucas Kanade Feature Tracker", 2000
- robust fit: Fischler and Bolles, "Random Sample Consensus", 1981

```python
class CameraMotion:
    def __init__(self, *, size: int = 640) -> None: ...
    def update(self, image, boxes=None) -> NDArray[float64]: ...   # [2, 3]
    def reset(self) -> None: ...
    ok: bool   # whether the latest update measured a motion
```

- `size`, 64 to 4096: images are shrunk by a whole factor until the longer side is at most this.
- `image`: `uint8`, `[height, width]` or `[height, width, 3]`, at least 32 pixels on each
  side after shrinking. The three channels
  are combined as `(c0 + 2 c1 + c2) / 4`, so RGB and BGR give the same.
- `boxes`, `[N, 4]` as `x1, y1, x2, y2` in image pixels: objects that may move by themselves.
  No corners are taken within 4 shrunk pixels of them (see step 3).
- The first call, and the first after `reset()`, return the identity with `ok` False. So does
  a call with insufficient matching background features. Images of another size raise `ValueError`.
- The same images give the same result on the same platform. The random choices use a fixed seed.
- The interpreter lock is held while the image is read and shrunk, and released while the rest works.
  One object serves one video; simultaneous
  calls raise `RuntimeError`, as in `Tracker`.

**Method.** All coordinates are pixel centres; results are converted to full-size pixels.

1. Shrink by the whole factor `f` with the mean of each `f x f` block (rows and columns left over
   are cut). Block sums are exact integers in `u32`, fused into one pass with special cases for
   factors 1, 2 and 3, so each output pixel is written once.
2. Pyramid: level 0 is the shrunk image. Each level below is half the one above, after a `[1 4 6 4 1] / 16`
   blur along the rows and then the columns (the same as `[1 2 1] / 4` twice). A level is made while its
   shorter side stays at least 32, up to 4 levels. From the fifth level on, a level is made only while the
   longer side is above 100 pixels, up to 6 levels. So size 640 gives 4 levels for 16:9 and 4:3 video, and
   size 1920 gives 6 levels for 1080p, the coarsest at 1/32 of the frame. A small image keeps its four levels
   while the shorter side allows, so a shift of a tenth of the frame is followed on it too.
3. Corners, taken in the current image for use in the next call: the smaller eigenvalue of the
   gradient matrix over a 7 x 7 window. The score map rolls that 7 x 7 sum over rows with a ring of
   seven horizontal sums. The image is divided into a 16 x 10 grid (16 along the longer side, 160
   cells), and the best corner of each cell counts if it is at least 1% of the best corner in the
   image, at least
   10 pixels from the border, and outside every box grown by 4 shrunk pixels on each side. A corner's window
   and its gradient reach 4 pixels, so a corner closer to a box sees the box's outline. The boxes are masked
   before the best corner is chosen, so their outlines and texture do not set the 1% limit. A grid spreads the
   corners over the background.
4. Flow of each corner from the previous image to this one: 15 x 15 window, coarse to fine, at most
   10 steps a level. A step ends a coarse level when it is below 0.1 pixels; the finest level goes on to
   0.03 pixels, which sets the accuracy. In the interior, one 17 x 17 bilinear grid gives the 15 x 15
   template, with its gradients as central differences of the grid one pixel away. On coarse levels
   a window may reach past the edge of the image: samples
   past the edge are masked, and at least half of the window must be real. A corner is dropped if its window
   does not lie inside the image at the end, if its gradient matrix is too flat to follow (smaller eigenvalue
   below 1, in squared grey levels summed over the window), or if the mean absolute difference of the two
   windows at the end is above 20 grey levels.
5. Fit of a turn, a scale and a shift (4 numbers): random rounds of two corners each, counting those that end
   within 1 pixel (shrunk image). There are at most 200 rounds, and fewer once the best count is 99% sure that a
   round draws two agreeing corners, which takes the share of agreeing corners squared. Then least squares on the
   agreeing corners, choose them again, and once more least squares.
6. Give up (`ok` False, identity) unless there are at least 12 followed corners, at least 10 agreeing, and at
   least 30% of the followed corners agree.

**Speed.** The exact integer fused shrink, rolling 7 x 7 corner score map and interior 17 x 17 template
gradient derivation take `CameraMotion` to 0.91 to 0.92 ms median at 1920 x 1080 RGB, 0.75 ms grey and
0.78 ms at 1280 x 720 RGB, on an Apple M5 with one thread. The 16 x 10 grid keeps accuracy at 20 of 20
benchmark warps and 24 of 24 random seeds within 0.5 pixels, with a worst error of 0.186 pixels. These
are on battery; repeat plugged in and on Linux.

BoT-SORT fits an affine matrix, with 6 numbers. Four are steadier when few corners agree, and
cover pan, tilt, roll and zoom.

**Targets.** On synthetic warps of a textured image (shift up to 5% of the width, zoom within 5%, turn within 3
degrees, 20% of the picture covered by objects moving on their own, noise of 3 grey
levels): corners of the image land within 0.5 pixels of the truth at 1920 x 1080, 95% of the time. At most 1.0 ms for
1920 x 1080 with three channels on an Apple M5, one thread; now met, at 0.91 to 0.92 ms.

## `botsort`

| | Value |
|---|---|
| Score levels | strong 0.6 (paper), weak 0.1 (ours), new track 0.7 (paper) |
| Stages | strong, then weak; `IoU` 0.2 (paper for the first, ours for the second) |
| Motion | our Kalman filter, on width and height as in the paper; our noise |
| Unseen tracks | kept 1 s (paper: 30 frames) |

Options: `strong_score`, `weak_score`, `new_track_score`, `min_iou`, `confirm_hits=1`,
`max_unseen_s`, `same_class=True`. Without `camera=` this is `bytetrack` with a higher bar
for new tracks, and the guide says so.

## Native interface

```python
_Engine.update(dets, time, camera: NDArray[float64] | None = None)   # [2, 3]

class _CameraMotion:
    def __init__(self, size: int) -> None: ...
    def update(self, image: NDArray[uint8], boxes: NDArray[float64]) -> tuple[NDArray[float64], bool]: ...
    # image C-contiguous, boxes [N, 4]
    def reset(self) -> None: ...
```

The native `update` reads the image and the boxes with the interpreter lock held: it shrinks the image
and copies the boxes. Then it releases the lock for the rest, as the engine does with `load` and `run`
(`CameraMotion::load` and `Frame::run` in Rust). Once the first part is done, another thread may reuse the
image buffer while the rest runs.

## Gate

1. Engine and reference agree on random videos with random matrices, for every motion model.
2. No measurable cost without `camera`. With it, `bytetrack` stays within the plan's speed targets.
3. On the `camera-100` benchmark scene with the true matrices, `botsort` switches fewer ids than without.
4. `CameraMotion` meets its targets above.
5. MOT17 moving-camera scores wait until its images are available; the labels alone do not have them.
