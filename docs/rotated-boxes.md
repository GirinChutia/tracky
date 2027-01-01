# Rotated boxes

Some detectors give boxes with an angle, for example for ships, parcels or vehicles seen from above.
All 11 presets can track them. Make the tracker with `geometry="oriented"`:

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

The angle is in radians, counterclockwise as seen in the image, and tracky normalizes it to
`[-pi/2, pi/2)`. A box turned by 180 degrees is the same box, and so is one turned by 90 degrees with
`w` and `h` swapped.

## Limits

- You can't change the geometry of a tracker with `reconfigure()`. Make a new tracker.
- MOT text files can't hold rotated boxes. [Export](tools.md#export-tracks-trackyexport) to CSV or COCO.
- Our [benchmark](benchmark.md) has no rotated boxes, so test the accuracy on your own video.

Every similarity and preference in [Configuration](config.md) works with rotated boxes.
[Decision 0008](decisions/0008-oriented-boxes.md) explains how each one handles the angle.
