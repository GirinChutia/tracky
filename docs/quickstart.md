# Quickstart

A detector finds objects in one frame at a time. tracky connects its boxes across frames and gives
each object an ID that stays the same. This guide covers the input, the output, and the time
between frames.

[Install tracky](../README.md#install) first. The Python examples run in order, as one program,
and need only NumPy. To track a video file without writing code, use the
[command line](command-line.md).

## Track your first objects

Give tracky one array for each frame, with one row for each box:

```python
import numpy as np
import tracky

tracker = tracky.Tracker("tracky", fps=30)

dets = np.array(
    [
        # x1, y1, x2, y2, score, class
        [100, 50, 140, 130, 0.9, 0],
        [300, 60, 360, 200, 0.8, 2],
    ],
    dtype=np.float32,
)
tracker.update(dets)
tracks = tracker.update(dets)
print(tracks.ids)
```

```text
[1 2]
```

Call `update` once for each frame, in order. It returns the tracks it found in that frame.

The first call returns an empty `Tracks`. tracky reports an object on its second match, so a false
detection in a single frame does not get an ID. Change this with
[`confirm_hits`](config.md#lifecycle).

`"tracky"` selects [this package's own default tracker](presets.md#tracky), a five-stage Kalman and
IoU/height-overlap preset built on the same engine. Pass `"bytetrack"`, `"botsort"`, `"ocsort"`, or
any of the other published presets to use a paper tracker instead;
[Choose and tune a tracker](choose-a-tracker.md) compares all 11 presets.

## Input format

| Column | Meaning |
|---|---|
| 0, 1 | `x1`, `y1`: top left corner, in pixels |
| 2, 3 | `x2`, `y2`: bottom right corner, in pixels |
| 4 | score (the detector's confidence), 0 to 1 |
| 5 | class, a whole number |

The shape is `[N, 6]`, and `N` can be 0. A contiguous `float32` array is used directly; other
numeric dtypes and layouts are copied and converted. `update` does not modify the input, and
another thread must not modify it until `update` returns.

Set the detector's score limit at or below the preset's weak level. That level is 0.1 in `tracky`,
`bytetrack`, `botsort`, `hybridsort`, `boosttrack`, and `tracktrack`, and 0.3 in `sfsort`; `sort`,
`ocsort`, `deepocsort`, and `cbiou` do not use weak boxes. tracky ignores boxes at or below the
weak level.

## Use your detector's results

`update_from` reads these results directly:

| Result | What tracky reads |
|---|---|
| Ultralytics `Results` | `boxes.xyxy`, `boxes.conf`, `boxes.cls`; for rotated models `obb.xywhr`, `obb.conf`, `obb.cls` |
| supervision `Detections` | `xyxy`, `confidence`, `class_id`; for rotated boxes `data["xyxyxyxy"]` |
| torchvision and Hugging Face | a mapping with `"boxes"`, `"scores"`, and `"labels"` |
| A list or tuple from a detector | the one result in it |

```python
result = {
    "boxes": np.array([[100, 50, 140, 130], [300, 60, 360, 200]], dtype=np.float32),
    "scores": np.array([0.9, 0.8], dtype=np.float32),
    "labels": np.array([0, 2]),
}
from_detector = tracky.Tracker("tracky", fps=30)
from_detector.update_from(result)
print(from_detector.update_from(result).ids)
```

```text
[1 2]
```

Rotated results need a tracker with [`geometry="oriented"`](rotated-boxes.md). For other formats,
see [Convert other box formats](#convert-other-box-formats).

## Read the tracks

As arrays, with one entry for each track:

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

| Array | In a loop | Dtype | Meaning |
|---|---|---|---|
| `ids` | `id` | `int64` | starts at 1 and is never reused by the same tracker |
| `boxes` | `box` | `float32` | `x1, y1, x2, y2`, smoothed by the tracker, so not exactly your input box |
| `scores` | `score` | `float32` | score of the latest detection matched to the track |
| `class_ids` | `class_id` | `int32` | class of that detection |
| `det_index` | `det_index` | `int32` | row of this frame's input, or -1 |
| `states` | `state` | `uint8` in the array; string in a loop | 0, 1, 2 in the array; `tentative`, `confirmed`, `lost` in a loop |
| `age_s` | `age_s` | `float32` | seconds since the track started |
| `unseen_s` | `unseen_s` | `float32` | seconds since the track was last matched |

IDs can have gaps, because a track that is never confirmed still consumes a number. Each `Tracks`
owns its arrays; later calls do not alter a returned result.

To write tracks to a CSV, MOT, or COCO file, see [Export](tools.md#export-tracks-trackyexport). To
draw them, see [Draw on your own frames](command-line.md#draw-on-your-own-frames).

## Match tracks to your detections

Tracks come in ID order, not in the order of your input, and some detections have no track. Use
`det_index` to find the input row behind each track, for example to attach names, masks or
keypoints:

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

If you ask for [lost tracks](#show-lost-tracks), their `det_index` is -1. NumPy reads -1 as "the
last row", so keep only the rows where `tracks.det_index >= 0` first.

## Give tracky the time

tracky uses the time between frames to predict where each object moved and to decide when to forget
it. Give it a frame rate or timestamps. There is no default, because a wrong guess would give wrong
results without an error.

Pass either `fps` when you create the tracker or `timestamp=` on every `update`. Passing both, or
neither, raises `ValueError`.

For a video file, pass `fps`. Then call `update` for every frame, including frames without
detections. Each call moves the time forward by `1 / fps`:

```python
empty = np.zeros((0, 6), dtype=np.float32)
tracks = tracker.update(empty)
print(len(tracks))
```

```text
0
```

For a live camera, pass timestamps. Leave out `fps` and give the time of each frame in seconds.
The tracking then stays correct when the camera drops frames:

```python
live = tracky.Tracker("tracky")
live.update(dets, timestamp=10.00)
tracks = live.update(dets, timestamp=10.20)  # five frames were dropped
print(tracks.ids, tracks.age_s.round(2))
```

```text
[1 2] [0.2 0.2]
```

Only the differences between timestamps matter, but each one must be later than the one before.
Otherwise `update` raises `ValueError`. With `Tracker(..., on_bad_time="skip")` it skips that frame,
returns an empty `Tracks` and increments `stats.skipped_frames`.

[Use tracky in an application](deployment.md#live-video) has a complete loop for a live camera.

## Use one tracker for each video

A tracker remembers the objects of one video, so make one for each video or camera. To reuse a
tracker for the next video, call `reset()`. It forgets the tracks and the time but keeps the ID
counter and stats, so IDs stay unique across both videos:

```python
tracker.reset()
tracker.update(dets)
print(tracker.update(dets).ids)
```

```text
[3 4]
```

For many cameras at once, use a [`StreamPool`](deployment.md#many-cameras-streampool).

## Show lost tracks

When tracky does not find an object in a frame, its track becomes lost. The tracker keeps it for a
while (1.5 seconds in `tracky`) in case the object returns. Results leave lost tracks out unless you
ask for them:

```python
shown = tracky.Tracker("tracky", fps=30, include=("lost",))
person = np.array([[100, 50, 140, 130, 0.9, 0]], dtype=np.float32)
shown.update(person)
shown.update(person)
for track in shown.update(empty):
    print(track.id, track.state, track.det_index, round(track.unseen_s, 3))
```

```text
1 lost -1 0.033
```

The box of a lost track is where tracky predicts the object is now. `include` can also hold
`"tentative"`, for new tracks that are not confirmed yet.

## Convert other box formats

From center and size, `cx, cy, w, h`:

```python
xywh = np.array([[120.0, 90.0, 40.0, 80.0]])
center, size = xywh[:, :2], xywh[:, 2:]
print(np.hstack([center - size / 2, center + size / 2]))
```

```text
[[100.  50. 140. 130.]]
```

From top left corner and size, `x, y, w, h`:

```python
xywh = np.array([[100.0, 50.0, 40.0, 80.0]])
boxes = np.hstack([xywh[:, :2], xywh[:, :2] + xywh[:, 2:]])
print(boxes)
```

```text
[[100.  50. 140. 130.]]
```

You can also pass boxes, scores, and classes as separate arrays. `class_ids` is optional and
defaults to 0:

```python
separate = tracky.Tracker("tracky", fps=30)
separate.update(boxes=boxes, scores=np.array([0.9]), class_ids=np.array([0]))
print(separate.update(boxes=boxes, scores=np.array([0.9])).ids)
```

```text
[1]
```

- If your boxes are fractions of the image, multiply `x1` and `x2` by the image width and `y1` and
  `y2` by its height.
- If your scores are percentages, divide them by 100.
- If your boxes are PyTorch tensors, use `tensor.detach().cpu().numpy()`.

## Handle invalid boxes

A detection is invalid if a value is NaN or infinite, if `x2 <= x1` or `y2 <= y1`, if a coordinate
is beyond 1,000,000 pixels in either direction, if the score is outside 0 to 1, or if the class is
not a whole number or if its absolute value is above 16,777,216.

By default `update` raises `ValueError` and changes nothing. The message names the first bad row:

```python
bad = np.array([[100, 50, 90, 130, 0.9, 0]], dtype=np.float32)
try:
    separate.update(bad)
except ValueError as error:
    print(error)
```

```text
dets[0] is not a valid box: [100.0, 50.0, 90.0, 130.0]. Use Tracker(..., invalid='drop') to ignore such boxes
```

A frame that raises does not count as a frame. If you use `fps` and want to go on, pass an empty
array in its place.

With `invalid="drop"` the tracker leaves bad rows out and counts them. `det_index` still refers to
the rows of the array you passed:

```python
forgiving = tracky.Tracker("tracky", fps=30, invalid="drop")
both = np.vstack([bad, person])
forgiving.update(both)
print(forgiving.update(both).det_index, forgiving.stats.invalid_boxes)
```

```text
[1] 2
```

An array with the wrong shape always raises `ValueError`.

## Check your setup with stats

`tracker.stats` counts events since the tracker was created or restored. `reset()` keeps the
counts.

```python
print(forgiving.stats)
```

```text
Stats(frames=2, skipped_frames=0, invalid_boxes=2, ignored_boxes=0, tracks_started=1, tracks_evicted=0, tracks_refused=0, embedder_calls=0, embedded_boxes=0)
```

If tracks are missing or IDs look wrong, check these counts first:

| Count | Meaning | What to check |
|---|---|---|
| `frames` | frames processed, without skipped or rejected frames | If it is lower than your frame count, some frames do not reach the tracker |
| `skipped_frames` | frames whose time did not move forward | Your timestamps: repeated, out of order, or in the wrong unit |
| `invalid_boxes` | bad rows dropped with `invalid="drop"` | Your box format, for example `x, y, w, h` passed as corners |
| `ignored_boxes` | boxes with scores at or below the weak level (0.1 in `tracky`, 0.5 in `sort`) | The score column and the score settings |
| `tracks_started` | new tracks, confirmed or not | If it is far above the number of objects, IDs keep changing or there are false detections |
| `tracks_evicted` | lost tracks removed to make room | `max_tracks` is too small |
| `tracks_refused` | new tracks not created for lack of room | `max_tracks` is too small |
| `embedder_calls`, `embedded_boxes` | work done by your [appearance model](reid.md) | How much time the model takes |

If the counts look right but IDs still change, go to
[Fix a tracking problem](choose-a-tracker.md#fix-a-tracking-problem).
