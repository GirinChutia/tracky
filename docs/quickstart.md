# Quickstart

This guide shows how to give each object that a detector finds the same ID
across video frames. You need Python and NumPy.
tracky is not on PyPI yet. Until the first release, build it from the
repository, as [Install](../README.md#install) shows.

The Python examples run in order, as one program.

## Input

A detector finds boxes in one frame at a time. Give tracky one array per frame,
with one row per box:

| Column | Meaning |
|---|---|
| 0, 1 | `x1`, `y1`: top left corner, in pixels |
| 2, 3 | `x2`, `y2`: bottom right corner, in pixels |
| 4 | score (the detector's confidence), 0 to 1 |
| 5 | class, a whole number |

The shape is `[N, 6]`. `N` can be 0. tracky uses a contiguous `float32` array as it
is and converts other number types and layouts. It never changes your array.

## Your first tracker

```python
import numpy as np
import tracky

tracker = tracky.Tracker("bytetrack", fps=30)

dets = np.array(
    [
        [100, 50, 140, 130, 0.9, 0],
        [300, 60, 360, 200, 0.8, 2],
    ],
    dtype=np.float32,
)
tracker.update(dets)
tracks = tracker.update(dets)
```

Call `update` once for each frame, in order. It returns the tracks seen in that
frame. A track is one object followed over time. `bytetrack` uses
`confirm_hits=2`, so the first call starts its tracks as tentative and the second
call confirms and returns them.

`"bytetrack"` is a preset, a ready-made set of settings. Other presets include
`"sort"`, `"ocsort"`, `"cbiou"`, `"sfsort"` and `"tracky"`, our own preset.
[Configuration](config.md#presets) lists them all and says [which preset](config.md#which-preset)
to pick.

`"sfsort"` also needs the size of your frames in pixels, as in
`tracky.Tracker("sfsort", fps=30, image_size=(1920, 1080))`.

## Use your detector's results

Pass a detector's result directly with `update_from`:

| Result | Read from |
|---|---|
| Ultralytics `Results` | `boxes.xyxy`, `boxes.conf`, `boxes.cls`; rotated models: `obb.xywhr`, `obb.conf`, `obb.cls` |
| supervision `Detections` | `xyxy`, `confidence`, `class_id`; rotated boxes: `data["xyxyxyxy"]` |
| torchvision and Hugging Face | a mapping with `"boxes"`, `"scores"` and `"labels"` |
| A list or tuple from a detector | exactly one result; call once per frame |

`update_from` reads boxes according to the tracker's geometry, so rotated results
need `geometry="oriented"`. This example uses a mapping, so it needs no detector:

```python
result = {
    "boxes": np.array([[100, 50, 140, 130], [300, 60, 360, 200]], dtype=np.float32),
    "scores": np.array([0.9, 0.8], dtype=np.float32),
    "labels": np.array([0, 2]),
}
from_detector = tracky.Tracker("bytetrack", fps=30)
from_detector.update_from(result)
tracks_from_detector = from_detector.update_from(result)
print(tracks_from_detector.ids)
```

```text
[1 2]
```

## Read the results

As arrays, with one entry per track:

```python
print(tracks.ids)
print(tracks.class_ids)
print(tracks.boxes)
```

```text
[1 2]
[0 2]
[[100.  50. 140. 130.]
 [300.  60. 360. 200.]]
```

Or one track at a time:

```python
for track in tracks:
    print(track.id, track.class_id, track.state, track.box.tolist())
```

```text
1 0 confirmed [100.0, 50.0, 140.0, 130.0]
2 2 confirmed [300.0, 60.0, 360.0, 200.0]
```

| Array | In a loop | Meaning |
|---|---|---|
| `ids` | `id` | starts at 1 and is never reused by the same tracker |
| `boxes` | `box` | `x1, y1, x2, y2`, smoothed by the tracker, so not exactly your input box |
| `scores` | `score` | score of the latest detection matched to the track |
| `class_ids` | `class_id` | class of that detection |
| `det_index` | `det_index` | row of this frame's input, or -1 |
| `states` | `state` | 0, 1, 2 in the array; `tentative`, `confirmed`, `lost` in a loop |
| `age_s` | `age_s` | seconds since the track started |
| `unseen_s` | `unseen_s` | seconds since the track was last matched |

IDs can have gaps. A track that never gets confirmed still uses up a number.

A `Tracks` result keeps its own arrays. Later calls do not change them.

## Match results to your detections

Tracks come in ID order, not in the order of your input, and some detections have
no track. Use `det_index` to find the input row behind each track, for example to
attach names, masks or keypoints, which tracky does not take.

```python
names = np.array(["bus", "person"])
dets = np.array(
    [
        [301, 60, 361, 200, 0.8, 2],
        [102, 50, 142, 130, 0.9, 0],
    ],
    dtype=np.float32,
)
tracks = tracker.update(dets)
print(tracks.ids)
print(tracks.det_index)
print(names[tracks.det_index])
```

```text
[1 2]
[1 0]
['person' 'bus']
```

A `det_index` of -1 means the track was not matched in this frame. That only
happens if you ask for [lost tracks](#show-lost-tracks). NumPy reads -1 as "the
last row", so filter those out first with `tracks.det_index >= 0`.

## Time

The tracker needs to know how much time passed between frames. It uses this to
predict where each object has moved, and to decide when to forget an object.
Give it a frame rate or timestamps. There is no default, because a wrong
guess would give wrong results without any error.

**A fixed frame rate.** Pass `fps`, as above. Then call `update` for every frame,
including the ones where the detector found nothing. Each call
moves time forward by `1 / fps`. If you skip a call, the tracker undercounts elapsed
time.

```python
empty = np.zeros((0, 6), dtype=np.float32)
tracks = tracker.update(empty)
print(len(tracks))
```

```text
0
```

**Timestamps.** Leave out `fps` and pass the time of each frame in seconds. Use
this for live cameras, which may drop frames, and for video with a changing frame
rate. Only the differences between timestamps matter.

```python
live = tracky.Tracker("bytetrack")
live.update(dets, timestamp=10.00)
tracks = live.update(dets, timestamp=10.20)  # five frames were dropped
print(tracks.ids, tracks.age_s.round(2))
```

```text
[1 2] [0.2 0.2]
```

Each timestamp must be later than the one before. Otherwise `update` raises an
error. With `Tracker(..., on_bad_time="skip")` it skips that frame instead,
returns no tracks and counts it in `stats.skipped_frames`.

With `fps`, a call that raises an error does not count as a frame. If you catch
the error and move on, pass an empty array in place of the bad frame.

## Convert your detector's output

You can convert the common formats with plain NumPy.

Boxes given as center and size, `cx, cy, w, h`:

```python
xywh = np.array([[120.0, 90.0, 40.0, 80.0]])
centre, size = xywh[:, :2], xywh[:, 2:]
boxes = np.hstack([centre - size / 2, centre + size / 2])
print(boxes)
```

```text
[[100.  50. 140. 130.]]
```

Boxes given as top left corner and size, `x, y, w, h`:

```python
xywh = np.array([[100.0, 50.0, 40.0, 80.0]])
boxes = np.hstack([xywh[:, :2], xywh[:, :2] + xywh[:, 2:]])
print(boxes)
```

```text
[[100.  50. 140. 130.]]
```

You can also pass boxes, scores and classes as separate arrays. `class_ids` is
optional and is 0 if you leave it out.

```python
scores = np.array([0.9])
class_ids = np.array([0])
converted = tracky.Tracker("bytetrack", fps=30)
converted.update(boxes=boxes, scores=scores, class_ids=class_ids)
tracks = converted.update(boxes=boxes, scores=scores, class_ids=class_ids)
print(tracks.ids)
```

```text
[1]
```

If your boxes are fractions of the image (0 to 1), multiply `x` by the image
width and `y` by the image height. If your scores are percentages, divide them by
100.

tracky also takes anything that `np.asarray` can read, including many tensors
held in CPU memory. Turn a tensor on a GPU, or one that records gradients, into a plain CPU array
first. In PyTorch, use `tensor.detach().cpu().numpy()`.

## Invalid input

A detection is invalid if:

- a value is NaN or infinite,
- `x2 <= x1` or `y2 <= y1`,
- a coordinate is beyond 1,000,000 pixels in either direction,
- the score is outside 0 to 1, or
- the class is not a whole number, or its absolute value is above 16,777,216.

By default `update` raises `ValueError` and nothing changes. The message names the
first bad row.

```python
bad = np.array([[100, 50, 90, 130, 0.9, 0]], dtype=np.float32)
try:
    converted.update(bad)
except ValueError as error:
    print(error)
```

```text
dets[0] is not a valid box: [100.0, 50.0, 90.0, 130.0]. Use Tracker(..., invalid='drop') to ignore such boxes
```

With `invalid="drop"` the tracker leaves bad rows out and counts them.
`det_index` still refers to the rows of the array you passed.

```python
forgiving = tracky.Tracker("bytetrack", fps=30, invalid="drop")
tracks = forgiving.update(np.vstack([bad, [100, 50, 140, 130, 0.9, 0]]))
print(tracks.det_index, forgiving.stats.invalid_boxes)
```

```text
[] 1
```

The valid box only starts a tentative track, so `det_index` is empty. The 1 is
`stats.invalid_boxes`, which counts the bad row.
An array with the wrong shape always raises.

## Show lost tracks

When an object is not found in a frame, its track becomes lost. The tracker keeps
it for a while (1 second in `bytetrack`) in case the object returns. Lost tracks
are left out of the results unless you ask for them.

```python
shown = tracky.Tracker("bytetrack", fps=30, include=("lost",))
shown.update(np.array([[100, 50, 140, 130, 0.9, 0]], dtype=np.float32))
shown.update(np.array([[100, 50, 140, 130, 0.9, 0]], dtype=np.float32))
tracks = shown.update(empty)
for track in tracks:
    print(track.id, track.state, track.det_index, round(track.unseen_s, 3))
```

```text
1 lost -1 0.033
```

A lost track's box is the predicted box for the current frame.

`include` can also hold `"tentative"`: new tracks that have not yet been matched
often enough to be confirmed. `sort` has these, and `bytetrack` has them because it
uses `confirm_hits=2` by default.

`sort` removes a track at its first miss, so it has no lost tracks unless you set
`max_unseen_s` above 0.

## One tracker per video

A tracker remembers the objects of one video stream. Make one tracker for each
video or camera. Do not feed frames from two videos into the same tracker.

To reuse a tracker for a new video, call `reset()`. It forgets all tracks and the
time but keeps counting IDs and stats, so IDs stay unique across both videos.

```python
tracker.reset()
tracker.update(dets)
tracks = tracker.update(dets)
print(tracks.ids)
```

```text
[3 4]
```

Different trackers can run in different threads. Two threads cannot use one tracker at once:
a call made while another thread is inside it raises `RuntimeError`.

## Moving cameras

If the camera pans, zooms or turns, the background moves in the image, and so do the
objects in it. A track predicted from the last frame is then in the wrong place, and a
fast pan can make the object lose its ID. `tracky.CameraMotion` measures how the background moved
between two images. Pass its matrix to `update` as `camera=`, and the tracks move with
the background before they are predicted. The `botsort` preset is built for this, and
`camera=` works with every preset.

```python
rng = np.random.default_rng(1)
street = np.kron(rng.integers(40, 220, (15, 20)), np.ones((16, 16))).astype(np.uint8)


def pan_frame(pan):
    """The street panned right by `pan` pixels, and one car in it, as a detector finds it."""
    image = np.roll(street, pan, axis=1)
    car = [100 + pan, 120, 160 + pan, 180]
    return image, np.array([[*car, 0.9, 0]], dtype=np.float32)


motion_camera = tracky.CameraMotion()
motion_tracker = tracky.Tracker("botsort", fps=30)
for pan in (0, 20, 40):
    image, dets = pan_frame(pan)
    matrix = motion_camera.update(image, boxes=dets[:, :4])
    tracks = motion_tracker.update(dets, camera=matrix)
    print(tracks.ids, motion_camera.ok, matrix[0, 2].round(1))
```

```text
[] False 0.0
[1] True 20.0
[1] True 20.0
```

The first frame has nothing to compare with, so `ok` is False and the matrix is the
identity. After that, `matrix[0, 2]` is the 20 pixels the background moved right.

Follow these rules:

- Call `motion_camera.update` once for each frame you pass to `tracker.update`, in the
  same order, and pass its matrix to that same call. Each matrix goes from the image of
  the previous call to this one, so an image you leave out breaks the chain.
- The boxes are in pixels of the image you pass to `camera.update`. Pass the detections'
  boxes: `CameraMotion` follows corner points in the image and skips those on boxed objects,
  which may move on their own. If you scale the
  image for the camera, scale the boxes the same way. A box with `x2 < x1` or `y2 < y1` raises
  in `camera.update`, even if the tracker uses `invalid="drop"`.
- If `tracker.update` raises and you try again, reuse the matrix. `camera.update` has
  already taken the image, and measuring the same image again gives no motion, which is
  the identity.
- `ok` says whether the last `update` measured camera motion. It is False for the first image,
  after `reset()`, and when too few corners agree. With a still camera and a textured
  background, `ok` is True and the matrix is very nearly the identity.

**Use the matrix only where the background has texture.** On a blank background, such as a
plain wall, empty sky or fog, a moving object can be mistaken for camera motion: `ok` is True and
the matrix moves the tracks by the object's motion. Without objects in view, `ok` is False.
In such scenes, call `tracker.update` without `camera=`.

`CameraMotion(size=640)` shrinks each image until its longer side is at most `size` pixels,
then measures. That size is fine for most video.

If you already know the motion, from a gimbal, an IMU or another library, pass the matrix
yourself. The matrix is `[[a, b, tx], [c, d, ty]]`, in pixels. It maps a point `(x, y)` of
the previous frame to `(a x + b y + tx, c x + d y + ty)` in this frame. So a pan is `tx` and
`ty`, a zoom is `a` and `d` (above 1 zooms in), and a turn is `b` and `c`.

```python
# The camera panned left, so the background moved 300 px to the right in the image.
moving = tracky.Tracker("botsort", fps=30)
moving.update(np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32))
shifted = np.array([[300, 0, 310, 10, 0.9, 0]], dtype=np.float32)
tracks = moving.update(shifted, camera=[[1, 0, 300], [0, 1, 0]])
print(tracks.ids)
```

```text
[1]
```

Without `camera=`, the same object would get a new ID.

With a still camera, leave `camera` out; it then costs nothing. The matrix is in
the pixels of the frames you pass in, so scale it too if you resize them. An invalid matrix
raises `ValueError` and changes nothing. It must be `[2, 3]` with finite
values, must not mirror or flatten the image (`a d - b c` above 0), and each stretch
must be between 0.01 and 100. The shifts must be at most 1,000,000 pixels. When
`on_bad_time="skip"` skips a frame, the tracker keeps its matrix and combines it with the
next one. If the result is outside these limits, `update` raises and nothing changes. Pass
`camera=None` to track with the motion kept so far, or call `reset()`.

## Appearance

A tracker that matches by appearance also needs an embedding for each detection: one row of
numbers from any model you choose, describing how the object looks. One person's rows should
be similar from frame to frame and different from other people's. The numbers here are made up.

```python
import numpy as np
import tracky

tracker = tracky.Tracker("botsort", fps=30, appearance=True)
dets = np.array([[100, 50, 140, 130, 0.9, 0], [300, 50, 340, 130, 0.9, 0]], dtype=np.float32)
# One row for each row of dets, in the same order. Every call uses the same width.
embeddings = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
tracker.update(dets, embeddings=embeddings)
tracks = tracker.update(dets, embeddings=embeddings)
print(tracks.ids)
```

```text
[1 2]
```

Rows are scaled to length 1 for you. A row of zeros means "no embedding" for that detection.
`update` raises an error if a tracker with appearance gets no `embeddings=`, or if a
tracker without appearance gets them. Read [Appearance](config.md#appearance) for what it does
and what it costs, and [Appearance embeddings](reid.md) for `tracky.reid`, which cuts out the
image crops and runs your ONNX model on them (no model weights are included).

To find a lost person who reappears somewhere else, use the `tracky` preset with
`reid=True` (re-identification). Its last stage
compares lost tracks with strong detections by their embeddings alone, with no box overlap
needed:

```python
reid = tracky.Tracker("tracky", fps=30, reid=True)
look = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
first = np.array([[100, 50, 140, 130, 0.9, 0]], dtype=np.float32)
reid.update(first, embeddings=look)
print(reid.update(first, embeddings=look).ids)
empty_embeddings = np.zeros((0, 3), dtype=np.float32)
print(reid.update(np.zeros((0, 6), dtype=np.float32), embeddings=empty_embeddings).ids)
far = np.array([[500, 50, 540, 130, 0.9, 0]], dtype=np.float32)
print(reid.update(far, embeddings=look).ids)
```

```text
[1]
[]
[1]
```

The lost track keeps its ID when the same look appears far away. Pass embeddings in
every call that has detections, and keep `max_unseen_s` above 0.

## Find problems with stats

`tracker.stats` counts what has happened since the tracker was created.

```python
print(forgiving.stats)
```

```text
Stats(frames=1, skipped_frames=0, invalid_boxes=1, ignored_boxes=0, tracks_started=1, tracks_evicted=0, tracks_refused=0, embedder_calls=0, embedded_boxes=0)
```

| Count | Meaning | If it is high, check |
|---|---|---|
| `frames` | frames processed | if it is lower than your frame count, frames are not reaching the tracker |
| `skipped_frames` | frames with a time that did not move forward | your timestamps: repeated, out of order or in the wrong unit |
| `invalid_boxes` | bad rows dropped with `invalid="drop"` | your box format, for example `x, y, w, h` passed as corners |
| `ignored_boxes` | boxes with scores at or below the weak level (0.1 in `bytetrack`, 0.5 in `sort`) | the score column and the score settings |
| `tracks_started` | new tracks, confirmed or not | far more than the number of objects in the video means IDs keep changing, or there are false detections |
| `tracks_evicted` | lost tracks removed to make room | `max_tracks` is too small |
| `tracks_refused` | new tracks not created for lack of room | `max_tracks` is too small |

`tracks_evicted` and `tracks_refused` do not raise errors, so check them if objects go
missing in busy scenes. [Configuration](config.md#which-setting-to-change) lists symptoms and the
settings that help.
