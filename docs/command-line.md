# Command line

`tracky run` tracks a video with an [Ultralytics](https://docs.ultralytics.com) model. It can save a
video with boxes, labels, and trails, and write the tracks to a file.

## Install

See [Install tracky](../README.md#install) for supported platforms. The command
line needs the `[video]` extra and Ultralytics:

```sh
pip install "tracky[video]"
pip install ultralytics
```

Ultralytics has its own license (AGPL-3.0). On Linux, drawing also needs the system packages
`libegl1`, `libgl1`, and `libfontconfig1`.

## Examples

```sh
# Draw the tracks
tracky run video.mp4 --model yolo26n.pt --save out.mp4

# Use another tracker, or your own config file
tracky run video.mp4 --model yolo26n.pt --save out.mp4 --tracker bytetrack
tracky run video.mp4 --model yolo26n.pt --save out.mp4 --tracker config.toml

# Find small or distant objects
tracky run video.mp4 --model yolo26n.pt --save out.mp4 --imgsz 1280

# Track only classes 0 and 2, without trails
tracky run video.mp4 --model yolo26n.pt --save out.mp4 --classes 0 2 --no-trails

# Write the tracks to files, without a video
tracky run video.mp4 --model yolo26n.pt --export tracks.csv --export tracks.json
```

## Options

Pass `--save`, `--export`, or both.

| Option | Default | What it does |
|---|---|---|
| `--model MODEL` | required | Ultralytics model name or path to its weights |
| `--save OUT.mp4` | none | Saves a video with the tracks drawn on it |
| `--export FILE` | none | Writes the tracks as `.csv`, `.txt` (MOT) or `.json` (COCO). Repeat it for several files |
| `--tracker NAME` | `tracky` | A [preset](presets.md), or a `.toml` or `.json` [config file](config.md#save-and-load) |
| `--imgsz N` | the model's own | Size at which the model sees each frame, 32 or more. Larger finds smaller objects, but runs slower |
| `--conf SCORE` | 0.1 | Lowest detection score to keep. tracky uses weak detections, so keep this low |
| `--classes ID ...` | all | Class IDs to keep. An ID that the model does not have is an error |
| `--device DEVICE` | chosen by Ultralytics | For example `cpu` or `cuda:0` |
| `--no-trails`, `--no-labels` | | Leaves out trails or labels |
| `--force` | | Replaces output files that exist |

`tracky --version` prints the version.

## What it writes

The video is an H.264 MP4 with no audio. Its frame size matches the input, rounded up to an even
width and height; an odd input width or height grows by one pixel. It keeps the input frame
timestamps and applies rotation metadata so phone videos come out upright.

Track files have one row or entry for each track in each frame, with the detector's class names.
[Export](tools.md#export-tracks-trackyexport) describes the three formats. A `.txt` file cannot hold
rotated boxes.

The command writes each output under a temporary name and renames it into place after the tracking
loop succeeds, so an interrupted run does not leave truncated files. It does not replace existing
files without `--force`, and it rejects an output path that equals the input video or another
output. Two outputs in one folder whose names differ only in case count as equal.

The command line has no appearance input. It exits with status 2 for any config that uses
appearance, including `deepocsort`, `appearance=True`, or `reid=True`, and for a config whose
`geometry` does not match the detector's boxes. Run errors print one line to stderr and exit 1;
argument errors exit 2. Ctrl-C exits 130.

## Draw on your own frames

`tracky.draw.Drawer` draws the same boxes, labels, and trails in your own program. It needs the
`tracky[video]` install, but not Ultralytics:

```python
import numpy as np
from tracky import Tracker
from tracky.draw import Drawer

tracker = Tracker("tracky", fps=30)
drawer = Drawer(names={0: "person"})
image = np.zeros((120, 200, 3), dtype=np.uint8)
dets = np.array([[80, 30, 120, 110, 0.9, 0]], dtype=np.float32)
tracker.update(dets)
tracks = tracker.update(dets + np.array([4, 0, 4, 0, 0, 0], dtype=np.float32))
drawn = drawer.draw(image, tracks, time=1 / 30)
print(drawn.shape, drawn.dtype)
```

```text
(120, 200, 3) uint8
```

`draw` takes a `[height, width, 3]` uint8 image in the drawer's color order, the tracks and the
frame time in seconds. The time must be finite and must not decrease; a backward time raises
`ValueError`. It returns a new, C-contiguous uint8 image with the same shape and color order and
does not modify the input. A wrong image dtype or shape, a wrong tracks object, or a non-finite
time also raises `ValueError`. For a new video, call `drawer.reset()` to clear the trails and the
previous time.

| `Drawer` option | Default | What it does |
|---|---|---|
| `names` | none | Class names as a mapping from class ID or a sequence, from class ID 0. A label is `person 12`, or `12` without a name |
| `trail_s` | 2.4 | Length of a trail in seconds, 0 or more; 0 turns trails off |
| `boxes`, `labels` | `True` | Draws the boxes and the labels |
| `brightness` | 0.86 | Darkens the image to a multiplier from 0 to 1; 1 leaves the image unchanged away from the drawings |
| `color_order` | `"bgr"` | The order of your image's colors: `"bgr"` as in OpenCV, or `"rgb"` |
