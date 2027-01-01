# Rotated boxes

<p align="center">
  <img src="assets/clips/harbor.webp" width="560" alt="Cargo boats in a harbor seen from directly above. Each boat has a rotated box and an ID, and a moving boat leaves a trail.">
</p>

Some detectors give oriented bounding boxes (OBBs) with an angle, for example for ships, parcels, or
vehicles seen from above. All 11 presets can track them. Make the tracker with
`geometry="oriented"`:

```python
import numpy as np
import tracky

tracker = tracky.Tracker("tracky", geometry="oriented", fps=30)
dets = np.array([[100, 50, 40, 20, 0.3, 0.9, 0]], dtype=np.float32)
tracker.update(dets)
tracks = tracker.update(dets)
print(tracks.boxes.shape)
```

```text
(1, 5)
```

With an Ultralytics rotated model, such as `yolo26n-obb.pt`, pass the result directly:
`tracker.update_from(result)`. The [command line](command-line.md) handles these models too.

## Input and output

| Geometry | `dets` | Separate arrays | `Tracks.boxes` |
|---|---|---|---|
| `"axis_aligned"` (the default) | `[N, 6]`: `x1, y1, x2, y2, score, class_id` | `boxes=[N, 4], scores=, class_ids=` | `float32 [M, 4]`: `x1, y1, x2, y2` |
| `"oriented"` | `[N, 7]`: `cx, cy, w, h, angle, score, class_id` | `boxes=[N, 5], scores=, class_ids=` | `float32 [M, 5]`: `cx, cy, w, h, angle` |

The angle is in radians. A positive angle turns the box counterclockwise in image coordinates,
where the `y` axis points down. The width axis is `u = (cos a, -sin a)` and the height axis is
`v = (sin a, cos a)`, so the four corners are `c ± (w / 2) u ± (h / 2) v`. tracky normalizes angles
to `[-pi/2, pi/2)` as `((angle + pi/2) mod pi) - pi/2`. A box turned by 180 degrees is the same box,
and a box turned by 90 degrees is the same box with `w` and `h` swapped. Input angles are normalized
when read and output angles when returned; the filter keeps the internal angle continuous.

An oriented row is valid when `cx`, `cy`, `w`, `h`, and `angle` are finite, `w > 0`, `h > 0`, the
box's axis-aligned bounds lie within ±1,000,000 pixels, the score is 0 to 1, and the class is a
whole number with absolute value at most 16,777,216. With `invalid="drop"`, bad rows are dropped and
counted in `stats.invalid_boxes`; the default `invalid="raise"` raises `ValueError` and changes
nothing.

## What rotated boxes do not support

- `sfsort` compares `w` and `h` as given. If a detector swaps them and turns the angle by 90 degrees, a
  track can get a new ID. Use another preset for such a detector.
- You cannot change the geometry of a tracker with `reconfigure()`. Make a new tracker.
- MOT text files cannot hold rotated boxes. [Export](tools.md#export-tracks-trackyexport) to CSV or
  COCO.
- The appearance and ReID paths use each box's axis-aligned bounding box (AABB) for overlap checks
  and crops. AABB overlap can differ from polygon overlap; see
  [Which boxes it embeds](reid.md#which-boxes-it-embeds).
- Our [benchmark](benchmark.md) has no rotated boxes, so test the accuracy on your own video.

Every similarity and preference in [Configuration](config.md) works with rotated boxes.
